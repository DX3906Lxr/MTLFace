import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.cuda.amp as amp
from torchvision import transforms

from common.data_prefetcher import DataPrefetcher
from common.grl import GradientReverseLayer
from common.ops import (
    age2group,
    apply_weight_decay,
    convert_to_ddp,
    get_dex_age,
    reduce_loss,
    reduce_tensor,
)
from common.sampler import RandomSampler
from head.cosface import CosFace

from train_dataset import MFDTrainDataset
from .aifr_primate_lite import AgeEstimationModule, backbone_dict_primate_lite


class FRTaskPrimateLite(object):
    def __init__(self, opt, logger):
        self.opt = opt
        self.logger = logger
        self.num_classes = None
        self.queue_embeddings = None
        self.queue_labels = None
        self.queue_genders = None
        self.queue_age_groups = None
        self._last_train_batch = None

    def set_loader(self):
        opt = self.opt
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.Resize([opt.image_size, opt.image_size]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, ], std=[0.5, ])
        ])

        train_dataset = MFDTrainDataset(
            csv_path=opt.csv_path,
            image_root=opt.image_root,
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
        self.num_classes = len(train_dataset.classes)

    def set_model(self):
        opt = self.opt
        backbone = backbone_dict_primate_lite[opt.backbone_name](
            input_size=opt.image_size,
            use_grad_checkpoint=opt.grad_checkpoint
        )
        head = CosFace(in_features=512, out_features=self.num_classes, s=opt.head_s, m=opt.head_m)
        estimation_network = AgeEstimationModule(input_size=opt.image_size, age_group=opt.age_group)
        da_discriminator = AgeEstimationModule(input_size=opt.image_size, age_group=opt.age_group)

        optimizer = torch.optim.SGD(
            list(backbone.parameters()) +
            list(head.parameters()) +
            list(estimation_network.parameters()) +
            list(da_discriminator.parameters()),
            momentum=opt.momentum,
            lr=opt.learning_rate
        )

        backbone, head, estimation_network, da_discriminator = convert_to_ddp(
            backbone, head, estimation_network, da_discriminator
        )
        self.backbone = backbone
        self.head = head
        self.estimation_network = estimation_network
        self.da_discriminator = da_discriminator
        self.optimizer = optimizer
        self.scaler = amp.GradScaler()
        self.grl = GradientReverseLayer()

        self.logger.modules = [optimizer, backbone, head, estimation_network, da_discriminator, self.scaler]
        if opt.restore_iter > 0:
            self.logger.load_checkpoints(opt.restore_iter)

    def adjust_learning_rate(self, step):
        assert step > 0, 'batch index should large than 0'
        opt = self.opt
        if step > opt.warmup:
            lr = opt.learning_rate * (opt.gamma ** np.sum(np.array(opt.milestone) < step))
        else:
            lr = step * opt.learning_rate / opt.warmup
        min_lr = max(0.0, float(getattr(opt, 'min_learning_rate', 0.0)))
        lr = max(min_lr, lr)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def compute_age_loss(self, x_age, x_group, ages):
        opt = self.opt
        return F.mse_loss(get_dex_age(x_age), ages) + F.cross_entropy(
            x_group,
            age2group(ages, age_group=opt.age_group).long()
        )

    def forward_da(self, x_id, ages):
        x_age, x_group = self.da_discriminator(self.grl(x_id))
        return self.compute_age_loss(x_age, x_group, ages)

    @staticmethod
    def _concat_all_gather(tensor):
        if not dist.is_initialized():
            return tensor
        gathered = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, tensor)
        return torch.cat(gathered, dim=0)

    def _enqueue(self, emb, labels, genders, age_groups):
        max_len = self.opt.pk_queue_size
        if self.queue_embeddings is None:
            self.queue_embeddings = emb
            self.queue_labels = labels
            self.queue_genders = genders
            self.queue_age_groups = age_groups
        else:
            self.queue_embeddings = torch.cat([self.queue_embeddings, emb], dim=0)[-max_len:]
            self.queue_labels = torch.cat([self.queue_labels, labels], dim=0)[-max_len:]
            self.queue_genders = torch.cat([self.queue_genders, genders], dim=0)[-max_len:]
            self.queue_age_groups = torch.cat([self.queue_age_groups, age_groups], dim=0)[-max_len:]

    def compute_pseudo_kin_loss(self, embedding, labels, ages, genders):
        opt = self.opt
        z = F.normalize(embedding, dim=1)
        head_weight = self.head.module.weight if hasattr(self.head, 'module') else self.head.weight
        proxy = F.normalize(head_weight[labels], dim=1)
        s_pos = torch.sum(z * proxy, dim=1)
        age_groups = age2group(ages, age_group=opt.age_group).long()

        if self.queue_embeddings is not None:
            cand_emb = torch.cat([z.detach(), self.queue_embeddings], dim=0)
            cand_labels = torch.cat([labels, self.queue_labels], dim=0)
            cand_genders = torch.cat([genders.long(), self.queue_genders], dim=0)
            cand_age_groups = torch.cat([age_groups, self.queue_age_groups], dim=0)
        else:
            cand_emb = z.detach()
            cand_labels = labels
            cand_genders = genders.long()
            cand_age_groups = age_groups

        losses = []
        bsz = z.size(0)
        for i in range(bsz):
            mask = (cand_labels != labels[i]) & (
                (cand_genders == genders[i].long()) |
                (genders[i].long() == -1) |
                (cand_genders == -1)
            ) & (
                torch.abs(cand_age_groups - age_groups[i]) <= 1
            )
            mask[i] = False
            if torch.any(mask):
                sim = torch.matmul(cand_emb[mask], z[i])
                k = min(opt.pk_topk, sim.numel())
                s_neg = torch.topk(sim, k=k, largest=True).values.mean()
                losses.append(F.relu(opt.pk_margin + s_neg - s_pos[i]))

        if not losses:
            return z.new_tensor(0.0)
        return torch.stack(losses).mean()

    def train(self, inputs, n_iter):
        opt = self.opt
        images, labels, ages, genders = inputs
        self._last_train_batch = (
            images.detach(),
            labels.detach(),
            ages.detach(),
            genders.detach(),
        )
        self.backbone.train()
        self.head.train()
        self.estimation_network.train()
        self.da_discriminator.train()

        if opt.amp:
            with amp.autocast():
                embedding, x_id, x_age = self.backbone(images, return_age=True)
            embedding = embedding.float()
            x_id = x_id.float()
            x_age = x_age.float()
        else:
            embedding, x_id, x_age = self.backbone(images, return_age=True)

        id_loss = F.cross_entropy(self.head(embedding, labels), labels)
        age_logits, age_group_logits = self.estimation_network(x_age)
        age_loss = self.compute_age_loss(age_logits, age_group_logits, ages)
        da_loss = self.forward_da(x_id, ages)
        pk_loss = self.compute_pseudo_kin_loss(embedding, labels, ages, genders)

        total = id_loss + \
                age_loss * opt.fr_age_loss_weight + \
                da_loss * opt.fr_da_loss_weight + \
                pk_loss * opt.pk_loss_weight

        scaled = self.scaler.scale(total) if opt.amp else total
        self.optimizer.zero_grad()
        scaled.backward()
        apply_weight_decay(
            self.backbone,
            self.head,
            self.estimation_network,
            weight_decay_factor=opt.weight_decay,
            wo_bn=True
        )
        if opt.amp:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        with torch.no_grad():
            q_emb = self._concat_all_gather(F.normalize(embedding.detach(), dim=1))
            q_label = self._concat_all_gather(labels.detach())
            q_gender = self._concat_all_gather(genders.long().detach())
            q_age_group = self._concat_all_gather(age2group(ages.detach(), age_group=opt.age_group).long())
            self._enqueue(q_emb, q_label, q_gender, q_age_group)

        id_loss, da_loss, age_loss, pk_loss = reduce_loss(id_loss, da_loss, age_loss, pk_loss)
        lr = self.optimizer.param_groups[0]['lr']
        self.logger.msg([id_loss, da_loss, age_loss, pk_loss, lr], n_iter)

    def validate(self, n_iter):
        if self._last_train_batch is None:
            if not dist.is_initialized() or dist.get_rank() == 0:
                print(f"[FR][val@{n_iter}] skip: no cached batch yet.")
            return

        opt = self.opt
        images, labels, ages, genders = self._last_train_batch

        self.backbone.eval()
        self.head.eval()
        self.estimation_network.eval()
        self.da_discriminator.eval()

        with torch.no_grad():
            with amp.autocast(enabled=opt.amp):
                embedding, x_id, x_age = self.backbone(images, return_age=True)
                logits = self.head(embedding, labels)
                age_logits, group_logits = self.estimation_network(x_age)
                da_loss = self.forward_da(x_id, ages)
                pk_loss = self.compute_pseudo_kin_loss(embedding, labels, ages, genders)

            id_loss = F.cross_entropy(logits.float(), labels)
            age_pred = get_dex_age(age_logits.float())
            group_true = age2group(ages, age_group=opt.age_group).long()
            age_mae = torch.abs(age_pred - ages).mean()
            id_acc = (torch.argmax(logits.float(), dim=1) == labels).float().mean()
            group_acc = (torch.argmax(group_logits.float(), dim=1) == group_true).float().mean()

            id_loss = reduce_tensor(id_loss.detach()).item()
            da_loss = reduce_tensor(da_loss.detach()).item()
            pk_loss = reduce_tensor(pk_loss.detach()).item()
            age_mae = reduce_tensor(age_mae.detach()).item()
            id_acc = reduce_tensor(id_acc.detach()).item()
            group_acc = reduce_tensor(group_acc.detach()).item()

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f"[FR][val@{n_iter}] "
                f"id_loss={id_loss:.4f}, da_loss={da_loss:.4f}, pk_loss={pk_loss:.4f}, "
                f"id_acc={id_acc * 100:.2f}%, age_mae={age_mae:.2f}, group_acc={group_acc * 100:.2f}%"
            )

        self.backbone.train()
        self.head.train()
        self.estimation_network.train()
        self.da_discriminator.train()
