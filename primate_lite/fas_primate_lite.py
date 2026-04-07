import torch
import torch.cuda.amp as amp
import torch.nn.functional as F
import torch.distributed as dist
from torchvision import transforms

from common.data_prefetcher import DataPrefetcher
from common.ops import convert_to_ddp, reduce_tensor
from common.sampler import RandomSampler
from common.networks import AgingModule, PatchDiscriminator

from train_dataset import MFDAgingDataset


class FASTaskPrimateLite(object):
    def __init__(self, opt, logger):
        self.opt = opt
        self.logger = logger
        self._last_train_batch = None

    def set_loader(self):
        opt = self.opt
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.Resize([opt.image_size, opt.image_size]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, ], std=[0.5, ])
        ])

        # 优先使用 fas_csv_path（fas_train.csv），未指定时回退到 csv_path
        fas_csv = getattr(opt, 'fas_csv_path', '') or opt.csv_path
        train_dataset = MFDAgingDataset(
            csv_path=fas_csv,
            image_root=opt.image_root,
            age_group=opt.age_group,
            total_pairs=opt.num_iter * opt.batch_size,
            transforms=train_transform
        )
        sampler = RandomSampler(
            train_dataset,
            batch_size=opt.batch_size,
            num_iter=opt.num_iter,
            restore_iter=opt.restore_iter,
            weights=None
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=opt.batch_size,
            sampler=sampler,
            pin_memory=True,
            num_workers=opt.num_worker,
            drop_last=True
        )
        self.prefetcher = DataPrefetcher(train_loader)

    def set_model(self):
        opt = self.opt
        generator = AgingModule(age_group=opt.age_group)
        discriminator = PatchDiscriminator(opt.age_group, norm_layer='sn', repeat_num=4)
        roi_discriminator = PatchDiscriminator(opt.age_group, norm_layer='sn', repeat_num=3)

        d_optim = torch.optim.Adam(discriminator.parameters(), opt.d_lr, betas=(0.5, 0.99))
        g_optim = torch.optim.Adam(generator.parameters(), opt.g_lr, betas=(0.5, 0.99))
        roi_d_optim = torch.optim.Adam(roi_discriminator.parameters(), opt.roi_d_lr, betas=(0.5, 0.99))

        generator, discriminator, roi_discriminator = convert_to_ddp(generator, discriminator, roi_discriminator)
        self.generator = generator
        self.discriminator = discriminator
        self.roi_discriminator = roi_discriminator
        self.d_optim = d_optim
        self.g_optim = g_optim
        self.roi_d_optim = roi_d_optim
        self.scaler = amp.GradScaler()

        self.logger.modules = [
            generator, discriminator, roi_discriminator, d_optim, g_optim, roi_d_optim, self.scaler
        ]
        if opt.restore_iter > 0:
            self.logger.load_checkpoints(opt.restore_iter)

    @staticmethod
    def _build_default_boxes(h, w):
        # eye, nose, muzzle
        return [
            [int(0.18 * w), int(0.18 * h), int(0.82 * w), int(0.52 * h)],
            [int(0.30 * w), int(0.36 * h), int(0.70 * w), int(0.72 * h)],
            [int(0.18 * w), int(0.50 * h), int(0.82 * w), int(0.96 * h)],
        ]

    @staticmethod
    def _pad_box(box, w, h, ratio=0.1):
        x1, y1, x2, y2 = box
        bw = x2 - x1
        bh = y2 - y1
        pw = int(bw * ratio)
        ph = int(bh * ratio)
        x1 = max(0, x1 - pw)
        y1 = max(0, y1 - ph)
        x2 = min(w, x2 + pw)
        y2 = min(h, y2 + ph)
        return [x1, y1, x2, y2]

    @staticmethod
    def _set_requires_grad(module, flag):
        for param in module.parameters():
            param.requires_grad_(flag)

    def _extract_rois(self, img, out_size):
        _, _, h, w = img.shape
        boxes = self._build_default_boxes(h, w)
        rois = []
        for box in boxes:
            x1, y1, x2, y2 = self._pad_box(box, w, h, ratio=0.1)
            patch = img[:, :, y1:y2, x1:x2]
            patch = F.interpolate(patch, size=(out_size, out_size), mode='bilinear', align_corners=False)
            rois.append(patch)
        return rois

    def train(self, inputs, n_iter):
        opt = self.opt
        backbone, age_estimation, source_img, target_img, source_label, target_label = inputs
        self._last_train_batch = (
            backbone,
            age_estimation,
            source_img.detach(),
            target_img.detach(),
            source_label.detach(),
            target_label.detach(),
        )
        backbone.eval()
        self.generator.train()
        self.discriminator.train()
        self.roi_discriminator.train()

        # D step
        self.d_optim.zero_grad()
        self.roi_d_optim.zero_grad()
        with torch.no_grad():
            with amp.autocast(enabled=opt.amp):
                x_1, x_2, x_3, x_4, x_5, x_id, x_age = backbone(source_img, return_shortcuts=True)
            x_1, x_2, x_3, x_4, x_5, x_id, x_age = \
                x_1.float(), x_2.float(), x_3.float(), x_4.float(), x_5.float(), x_id.float(), x_age.float()

        g_source = self.generator(source_img, x_1, x_2, x_3, x_4, x_5, x_id, x_age, condition=target_label)

        d1_logit = self.discriminator(target_img, target_label)
        d3_logit = self.discriminator(g_source.detach().float(), target_label)
        d_loss_global = 0.5 * (torch.mean((d1_logit - 1) ** 2) + torch.mean(d3_logit ** 2))

        target_rois_56 = self._extract_rois(target_img, out_size=56)
        fake_rois_56 = self._extract_rois(g_source.detach().float(), out_size=56)
        d_loss_local = source_img.new_tensor(0.0)
        for real_roi, fake_roi in zip(target_rois_56, fake_rois_56):
            d_real = self.roi_discriminator(real_roi, target_label)
            d_fake = self.roi_discriminator(fake_roi, target_label)
            d_loss_local = d_loss_local + 0.5 * (torch.mean((d_real - 1) ** 2) + torch.mean(d_fake ** 2))
        d_loss_local = d_loss_local / len(target_rois_56)
        d_loss = d_loss_global + opt.lambda_plfd_d * d_loss_local
        d_loss.backward()
        self.d_optim.step()
        self.roi_d_optim.step()

        # G step
        self._set_requires_grad(self.discriminator, False)
        self._set_requires_grad(self.roi_discriminator, False)
        self._set_requires_grad(age_estimation, False)
        try:
            self.g_optim.zero_grad()
            with amp.autocast(enabled=opt.amp):
                _, g_x_id, g_x_age = backbone(g_source, return_age=True)
            g_x_id, g_x_age = g_x_id.float(), g_x_age.float()

            g_logit = self.discriminator(g_source, target_label)
            g_loss_global = 0.5 * torch.mean((g_logit - 1) ** 2)
            fas_id_loss = F.mse_loss(x_id, g_x_id)
            fas_age_loss = F.cross_entropy(age_estimation(g_x_age)[1], target_label)

            fake_rois_56 = self._extract_rois(g_source, out_size=56)
            g_loss_local = source_img.new_tensor(0.0)
            for fake_roi in fake_rois_56:
                g_local = self.roi_discriminator(fake_roi, target_label)
                g_loss_local = g_loss_local + 0.5 * torch.mean((g_local - 1) ** 2)
            g_loss_local = g_loss_local / len(fake_rois_56)

            source_rois_112 = self._extract_rois(source_img, out_size=112)
            fake_rois_112 = self._extract_rois(g_source, out_size=112)
            local_id_loss = source_img.new_tensor(0.0)
            for src_roi, gen_roi in zip(source_rois_112, fake_rois_112):
                _, src_id, _ = backbone(src_roi, return_age=True)
                _, gen_id, _ = backbone(gen_roi, return_age=True)
                local_id_loss = local_id_loss + F.mse_loss(src_id.float(), gen_id.float())
            local_id_loss = local_id_loss / len(source_rois_112)

            total_loss = (
                g_loss_global * opt.fas_gan_loss_weight
                + fas_id_loss * opt.fas_id_loss_weight
                + fas_age_loss * opt.fas_age_loss_weight
                + g_loss_local * opt.lambda_plfd
                + local_id_loss * opt.lambda_lid
            )

            scaled = self.scaler.scale(total_loss) if opt.amp else total_loss
            scaled.backward()
            if opt.amp:
                self.scaler.step(self.g_optim)
                self.scaler.update()
            else:
                self.g_optim.step()
        finally:
            self._set_requires_grad(self.discriminator, True)
            self._set_requires_grad(self.roi_discriminator, True)
            self._set_requires_grad(age_estimation, True)

        self.logger.msg(
            [d1_logit, d3_logit, d_loss_local, g_logit, g_loss_local, fas_id_loss, local_id_loss, fas_age_loss],
            n_iter
        )

    def validate(self, n_iter):
        if self._last_train_batch is None:
            if not dist.is_initialized() or dist.get_rank() == 0:
                print(f"[FAS][val] skip: no cached batch yet.")
            return

        opt = self.opt
        backbone, age_estimation, source_img, target_img, _, target_label = self._last_train_batch

        gen_mode = self.generator.training
        dis_mode = self.discriminator.training
        roi_dis_mode = self.roi_discriminator.training
        bb_mode = backbone.training
        age_mode = age_estimation.training

        self.generator.eval()
        self.discriminator.eval()
        self.roi_discriminator.eval()
        backbone.eval()
        age_estimation.eval()

        try:
            with torch.no_grad():
                with amp.autocast(enabled=opt.amp):
                    x_1, x_2, x_3, x_4, x_5, x_id, x_age = backbone(source_img, return_shortcuts=True)
                    g_source = self.generator(
                        source_img, x_1, x_2, x_3, x_4, x_5, x_id, x_age, condition=target_label
                    )

                    d_real = self.discriminator(target_img, target_label)
                    d_fake = self.discriminator(g_source, target_label)
                    _, src_id, _ = backbone(source_img, return_age=True)
                    _, gen_id, gen_age = backbone(g_source, return_age=True)
                    age_group_logits = age_estimation(gen_age.float())[1]

                d_gap = torch.mean(d_real.float()) - torch.mean(d_fake.float())
                id_preserve = F.mse_loss(src_id.float(), gen_id.float())
                age_target_acc = (
                    torch.argmax(age_group_logits.float(), dim=1) == target_label
                ).float().mean()

                fake_rois = self._extract_rois(g_source.float(), out_size=56)
                local_scores = []
                for fake_roi in fake_rois:
                    local_scores.append(torch.mean(self.roi_discriminator(fake_roi, target_label).float()))
                roi_score = torch.stack(local_scores).mean() if local_scores else source_img.new_tensor(0.0)

                d_gap = reduce_tensor(d_gap.detach()).item()
                id_preserve = reduce_tensor(id_preserve.detach()).item()
                age_target_acc = reduce_tensor(age_target_acc.detach()).item()
                roi_score = reduce_tensor(roi_score.detach()).item()

            if not dist.is_initialized() or dist.get_rank() == 0:
                print(
                    f"[FAS][val] "
                    f"d_gap={d_gap:.4f}, id_preserve={id_preserve:.4f}, "
                    f"age_target_acc={age_target_acc * 100:.2f}%, roi_score={roi_score:.4f}"
                )
        finally:
            self.generator.train(gen_mode)
            self.discriminator.train(dis_mode)
            self.roi_discriminator.train(roi_dis_mode)
            backbone.train(bb_mode)
            age_estimation.train(age_mode)
