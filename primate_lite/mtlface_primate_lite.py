import argparse
import glob
import os
import os.path as osp
import tqdm

import torch

from common.ops import LoggerX, load_network

from .fas_primate_lite import FASTaskPrimateLite
from .fr_primate_lite import FRTaskPrimateLite


def _unwrap(module):
    return module.module if hasattr(module, "module") else module


class MTLFacePrimateLite(object):
    def __init__(self, opt):
        self.opt = opt
        self.logger = LoggerX(save_root=opt.output_dir)

        self.fr = FRTaskPrimateLite(opt, self.logger)
        self.fr.set_loader()
        self.fr.set_model()

        self.fas = None
        if opt.train_fas:
            self.fas = FASTaskPrimateLite(opt, self.logger)
            self.fas.set_loader()
            self.fas.set_model()

        if opt.restore_iter == 0 and getattr(opt, 'warmstart_tar', None):
            self._warm_start_from_tar()
        elif opt.restore_iter == 0 and opt.warmstart_ckpt_dir:
            self._warm_start_from_joint_ckpt()

    def _resolve_warmstart_iter(self):
        opt = self.opt
        if opt.warmstart_iter not in ('latest', 'auto', '-1'):
            return int(opt.warmstart_iter)

        pattern = osp.join(opt.warmstart_ckpt_dir, "backbone-*")
        cands = glob.glob(pattern)
        iters = []
        for p in cands:
            name = osp.basename(p)
            try:
                iters.append(int(name.split('-')[-1]))
            except ValueError:
                continue
        if not iters:
            raise FileNotFoundError(
                f"Cannot find backbone-* in {opt.warmstart_ckpt_dir} for auto warm-start."
            )
        return max(iters)

    def _log_load(self, module_name, strict, missing_keys, unexpected_keys):
        if self.opt.local_rank != 0:
            return
        print(f"[WarmStart][{module_name}] strict={strict}")
        print(f"  missing_keys: {len(missing_keys)}")
        if missing_keys:
            print(f"  sample_missing: {missing_keys[:min(10, len(missing_keys))]}")
        print(f"  unexpected_keys: {len(unexpected_keys)}")
        if unexpected_keys:
            print(f"  sample_unexpected: {unexpected_keys[:min(10, len(unexpected_keys))]}")

    def _load_one(self, module, ckpt_path, strict, module_name):
        if not osp.exists(ckpt_path):
            if self.opt.local_rank == 0:
                print(f"[WarmStart][{module_name}] skip, missing checkpoint: {ckpt_path}")
            return
        model = _unwrap(module)
        state = load_network(ckpt_path)
        if self.opt.local_rank == 0:
            print(f"[WarmStart][{module_name}] loading from: {ckpt_path}")
            print(f"  checkpoint_keys: {len(state)}")
            print(f"  model_keys: {len(model.state_dict())}")

        incompatible = model.load_state_dict(state, strict=strict)
        self._log_load(module_name, strict, incompatible.missing_keys, incompatible.unexpected_keys)

    def _warm_start_from_tar(self):
        """从官方 mtlface_checkpoints.tar 初始化 backbone 和 estimation_network。
        encoder.*        -> backbone          (strict=False, 允许 CSA 新参数)
        age_estimator.*  -> estimation_network (跳过，官方 group_output 维度=7 不匹配)
        decoder.*        -> generator          (strict=False + shape 过滤，
                                               官方 decoder 为 StyleGAN2 架构，
                                               与 AgingModule UNet 架构不同，
                                               匹配率预计较低，仅加载能对应的权重)
        """
        opt = self.opt
        tar_path = opt.warmstart_tar
        if not osp.exists(tar_path):
            if opt.local_rank == 0:
                print(f"[WarmStart][tar] 文件不存在，跳过: {tar_path}")
            return

        if opt.local_rank == 0:
            print("\n" + "=" * 80)
            print("MTLFace-Primate-Lite Warm-Start from official tar")
            print(f"  tar: {tar_path}")
            print("  encoder.*        -> backbone        (strict=False)")
            print("  age_estimator.*  -> estimation_network (跳过，维度不匹配)")
            print("  decoder.*        -> generator        (strict=False + shape 过滤)")
            print("=" * 80 + "\n")

        pretrained = torch.load(tar_path, map_location='cpu')

        # ── backbone <- encoder.* ────────────────────────────────────────────
        backbone_model = _unwrap(self.fr.backbone)
        encoder_state = {k.replace('encoder.', ''): v
                         for k, v in pretrained.items() if k.startswith('encoder.')}
        bb_state = backbone_model.state_dict()
        filtered = {k: v for k, v in encoder_state.items()
                    if k in bb_state and v.shape == bb_state[k].shape}
        bb_state.update(filtered)
        incompat = backbone_model.load_state_dict(bb_state, strict=False)
        if opt.local_rank == 0:
            print(f"[WarmStart][backbone] loaded {len(filtered)}/{len(bb_state)} keys")
            self._log_load('backbone', False, incompat.missing_keys, incompat.unexpected_keys)

        # ── estimation_network：跳过 ─────────────────────────────────────────
        # 官方 age_estimator.group_output_layer 输出维度=7（7个年龄组），
        # 与当前 age_group=5 不匹配，让 estimation_network 完全从头训练。
        if opt.local_rank == 0:
            print(f"[WarmStart][estimation_network] 跳过（官方 group_output 维度=7 "
                  f"<> 当前 age_group={opt.age_group}），保持随机初始化")

        # ── generator <- decoder.* ───────────────────────────────────────────
        # 官方 decoder 为 StyleGAN2 架构，AgingModule 为 UNet 上采样架构，
        # 两者结构不同，仅加载 key 名称和 shape 均能匹配的权重。
        if self.fas is not None:
            generator_model = _unwrap(self.fas.generator)
            decoder_state = {k.replace('decoder.', ''): v
                             for k, v in pretrained.items() if k.startswith('decoder.')}
            gen_state = generator_model.state_dict()
            filtered_gen = {k: v for k, v in decoder_state.items()
                            if k in gen_state and v.shape == gen_state[k].shape}
            if filtered_gen:
                gen_state.update(filtered_gen)
                incompat_gen = generator_model.load_state_dict(gen_state, strict=False)
                if opt.local_rank == 0:
                    print(f"[WarmStart][generator] loaded {len(filtered_gen)}/{len(gen_state)} keys "
                          f"(官方 decoder 共 {len(decoder_state)} keys，"
                          f"架构不同导致大部分无法匹配属正常现象)")
                    self._log_load('generator', False,
                                   incompat_gen.missing_keys, incompat_gen.unexpected_keys)
            else:
                if opt.local_rank == 0:
                    print(f"[WarmStart][generator] 0/{len(gen_state)} keys 匹配 "
                          f"（官方 StyleGAN2 decoder 与 AgingModule 架构完全不同），保持随机初始化")
        else:
            if opt.local_rank == 0:
                print("[WarmStart][generator] FAS 未启用，跳过")

    def _warm_start_from_joint_ckpt(self):
        opt = self.opt
        warm_iter = self._resolve_warmstart_iter()
        if opt.local_rank == 0:
            print("\n" + "=" * 80)
            print("MTLFace-Primate-Lite Warm-Start")
            print(f"  warmstart_ckpt_dir: {opt.warmstart_ckpt_dir}")
            print(f"  warmstart_iter: {warm_iter}")
            print("  backbone strict=False (allow CSA new params)")
            print("  head / estimation_network / da_discriminator strict=True")
            print("  generator / discriminator strict=True")
            print("  roi_discriminator keeps random init (new module)")
            print("=" * 80 + "\n")

        base = opt.warmstart_ckpt_dir
        self._load_one(self.fr.backbone, osp.join(base, f"backbone-{warm_iter}"), strict=False, module_name="backbone")
        self._load_one(self.fr.head, osp.join(base, f"head-{warm_iter}"), strict=True, module_name="head")
        self._load_one(
            self.fr.estimation_network,
            osp.join(base, f"estimation_network-{warm_iter}"),
            strict=True,
            module_name="estimation_network"
        )
        self._load_one(
            self.fr.da_discriminator,
            osp.join(base, f"da_discriminator-{warm_iter}"),
            strict=True,
            module_name="da_discriminator"
        )

        if self.fas is not None:
            self._load_one(self.fas.generator, osp.join(base, f"generator-{warm_iter}"), strict=True, module_name="generator")
            self._load_one(
                self.fas.discriminator,
                osp.join(base, f"discriminator-{warm_iter}"),
                strict=True,
                module_name="discriminator"
            )
            if opt.local_rank == 0:
                roi_state = _unwrap(self.fas.roi_discriminator).state_dict()
                print(f"[WarmStart][roi_discriminator] random init keys: {len(roi_state)}")

    @staticmethod
    def parser():
        parser = argparse.ArgumentParser(description='MTLFace-Primate-Lite Joint Training')
        parser.add_argument("--csv_path", type=str, required=True)
        parser.add_argument("--fas_csv_path", type=str, default="",
                            help="FAS 训练集 CSV 路径（fas_train.csv）。"
                                 "若不指定则与 --csv_path 相同（阶段一 AIFR only 时可不传）。")
        parser.add_argument("--image_root", type=str, required=True)
        parser.add_argument("--output_dir", type=str, default='./output_mtlface_primate_lite')

        parser.add_argument("--train_fr", action='store_true')
        parser.add_argument("--train_fas", action='store_true')

        parser.add_argument("--backbone_name", type=str, default='ir50',
                            choices=['ir34', 'ir50', 'ir64', 'ir101', 'irse101'])
        parser.add_argument("--head_s", type=float, default=64.0)
        parser.add_argument("--head_m", type=float, default=0.35)

        parser.add_argument("--weight_decay", type=float, default=5e-4)
        parser.add_argument("--momentum", type=float, default=0.9)

        parser.add_argument("--fr_age_loss_weight", type=float, default=0.001)
        parser.add_argument("--fr_da_loss_weight", type=float, default=0.002)
        parser.add_argument("--age_group", type=int, default=5)

        parser.add_argument("--gamma", type=float, default=0.1)
        parser.add_argument("--milestone", type=int, nargs='*', default=[20000, 23000])
        parser.add_argument("--warmup", type=int, default=1000)
        parser.add_argument("--learning_rate", type=float, default=0.01)

        parser.add_argument("--image_size", type=int, default=112)
        parser.add_argument("--num_iter", type=int, default=10000)
        parser.add_argument("--restore_iter", type=int, default=0)
        parser.add_argument("--batch_size", type=int, default=64)
        parser.add_argument("--val_interval", type=int, default=1000)
        parser.add_argument("--num_worker", type=int, default=8)
        parser.add_argument("--local_rank", type=int, default=0)
        parser.add_argument("--amp", action='store_true')
        parser.add_argument("--grad_checkpoint", action='store_true')

        parser.add_argument("--d_lr", type=float, default=5e-5)
        parser.add_argument("--g_lr", type=float, default=5e-5)
        parser.add_argument("--roi_d_lr", type=float, default=1e-4)
        parser.add_argument("--fas_gan_loss_weight", type=float, default=75.0)
        parser.add_argument("--fas_id_loss_weight", type=float, default=0.002)
        parser.add_argument("--fas_age_loss_weight", type=float, default=10.0)

        parser.add_argument("--pk_margin", type=float, default=0.15)
        parser.add_argument("--pk_loss_weight", type=float, default=0.10)
        parser.add_argument("--pk_topk", type=int, default=5)
        parser.add_argument("--pk_queue_size", type=int, default=4096)

        parser.add_argument("--lambda_plfd_d", type=float, default=1.0)
        parser.add_argument("--lambda_plfd", type=float, default=10.0)
        parser.add_argument("--lambda_lid", type=float, default=0.001)

        parser.add_argument("--warmstart_ckpt_dir", type=str, default="")
        parser.add_argument("--warmstart_iter", type=str, default="latest")
        parser.add_argument("--warmstart_tar", type=str, default="",
                            help="官方 mtlface_checkpoints.tar 路径，优先于 warmstart_ckpt_dir")
        return parser

    def fit(self):
        opt = self.opt
        for n_iter in tqdm.trange(opt.restore_iter + 1, opt.num_iter + 1, disable=(opt.local_rank != 0)):
            fr_inputs = self.fr.prefetcher.next()
            if opt.train_fr:
                self.fr.adjust_learning_rate(n_iter)
                self.fr.train(fr_inputs, n_iter)

            if opt.train_fas and self.fas is not None:
                fas_inputs = self.fas.prefetcher.next()
                _fas_inputs = [
                    self.fr.backbone.module,
                    self.fr.estimation_network,
                    fr_inputs[0],
                    fas_inputs[0],
                    fr_inputs[1],
                    fas_inputs[1]
                ]
                self.fas.train(_fas_inputs, n_iter)

            if n_iter % opt.val_interval == 0:
                if opt.train_fr:
                    self.fr.validate(n_iter)
                if opt.train_fas and self.fas is not None:
                    self.fas.validate(n_iter)
                self.logger.checkpoints(n_iter)
