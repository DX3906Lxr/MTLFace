#!/usr/bin/env python
"""
finetune_human.py

对 AgeDB / FGNET / CACD 人类面孔数据集进行微调。
从联合训练（AIFR+FAS）的权重出发，在指定的人类数据集上进行
少量迭代的 AIFR 微调，以提升人类面孔的跨年龄识别性能。

用法:
    python validation/finetune_human.py \
        --dataset-name  AgeDB \
        --train-csv     dataset/train_agedb.csv \
        --test-csv      dataset/test_agedb.csv \
        --image-root    dataset \
        --joint-ckpt-dir output/joint/save_models \
        --joint-iter    100000 \
        --output-dir    output/finetune/agedb \
        --age-group     5 \
        --num-iter      5000 \
        --batch-size    32 \
        --lr            1e-4
"""
import argparse
import os
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, osp.join(osp.dirname(__file__), '..'))

from common.ops import load_network, get_dex_age, human_age2group
from primate_lite.aifr_primate_lite import (
    AIResNetPrimateLite, AgeEstimationModule, backbone_dict_primate_lite
)
from train_dataset import MFDTrainDataset
from validate_model_primate_lite import MTLFacePrimateLiteValidator


def finetune(
    dataset_name: str,
    train_csv: str,
    test_csv: str,
    image_root: str,
    joint_ckpt_dir: str,
    joint_iter: int,
    output_dir: str,
    age_group: int = 5,
    num_iter: int = 5000,
    batch_size: int = 32,
    lr: float = 1e-4,
    image_size: int = 112,
    num_workers: int = 4,
    num_fas_samples: int = 50,
    use_human_age_group: bool = True,   # 人类数据集微调默认启用人类年龄分组
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[{dataset_name}] 微调设备: {device}")

    # ── 加载联合训练权重 ─────────────────────────────────────
    print(f"[{dataset_name}] 加载联合训练权重 (iter={joint_iter})...")
    backbone = backbone_dict_primate_lite['ir50'](input_size=image_size)
    bb_path = osp.join(joint_ckpt_dir, f'backbone-{joint_iter}')
    backbone.load_state_dict(load_network(bb_path))
    backbone = backbone.to(device)

    estimation_network = AgeEstimationModule(
        input_size=image_size, age_group=age_group
    )
    est_path = osp.join(joint_ckpt_dir, f'estimation_network-{joint_iter}')
    estimation_network.load_state_dict(load_network(est_path))
    estimation_network = estimation_network.to(device)

    print(f"  ✓ backbone: {bb_path}")
    print(f"  ✓ estimation_network: {est_path}")

    # ── 数据集 ───────────────────────────────────────────────
    if not osp.exists(train_csv):
        print(f"  ⚠ 训练集 CSV 不存在: {train_csv}，跳过微调，直接验证")
        _run_validation(
            dataset_name, joint_ckpt_dir, joint_iter,
            test_csv, image_root, age_group, num_fas_samples, output_dir,
            use_human_age_group=use_human_age_group,
        )
        return

    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.Resize([image_size, image_size]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    train_dataset = MFDTrainDataset(
        csv_path=train_csv,
        image_root=image_root,
        transforms=transform,
    )
    if len(train_dataset) == 0:
        print(f"  ⚠ 训练集为空: {train_csv}，跳过微调")
        _run_validation(
            dataset_name, joint_ckpt_dir, joint_iter,
            test_csv, image_root, age_group, num_fas_samples, output_dir,
            use_human_age_group=use_human_age_group,
        )
        return

    num_classes = len(train_dataset.classes)
    print(f"  训练样本: {len(train_dataset)}, 个体数: {num_classes}")

    from head.cosface import CosFace
    head = CosFace(in_features=512, out_features=num_classes, s=64.0, m=0.35)
    head = head.to(device)

    # 微调时所有参数一起训练，使用较小学习率
    optimizer = torch.optim.Adam(
        list(backbone.parameters()) +
        list(head.parameters()) +
        list(estimation_network.parameters()),
        lr=lr,
        weight_decay=5e-4,
    )

    # 简单的 DataLoader（不用 DDP，微调数据量小）
    loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    # ── 微调训练循环 ─────────────────────────────────────────
    print(f"\n[{dataset_name}] 开始微调，共 {num_iter} 次迭代...")
    backbone.train()
    head.train()
    estimation_network.train()

    n_iter = 0
    log_path = osp.join(output_dir, 'finetune.log')
    with open(log_path, 'w', encoding='utf-8') as log_f:
        while n_iter < num_iter:
            for images, labels, ages, genders in loader:
                if n_iter >= num_iter:
                    break
                images  = images.to(device)
                labels  = labels.to(device)
                ages    = ages.to(device)
                genders = genders.to(device)

                embedding, x_id, x_age = backbone(images, return_age=True)

                id_loss = F.cross_entropy(head(embedding, labels), labels)

                age_logits, age_group_logits = estimation_network(x_age)
                age_target = human_age2group(ages, age_group=age_group).long()
                age_loss = (
                    F.mse_loss(get_dex_age(age_logits), ages)
                    + F.cross_entropy(age_group_logits, age_target)
                )

                loss = id_loss + 0.01 * age_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                n_iter += 1
                if n_iter % 500 == 0 or n_iter == 1:
                    msg = (f"iter {n_iter:6d}/{num_iter} | "
                           f"id_loss={id_loss.item():.4f} | "
                           f"age_loss={age_loss.item():.4f}")
                    print(f"  {msg}")
                    log_f.write(msg + '\n')
                    log_f.flush()

    print(f"\n[{dataset_name}] 微调完成")

    # ── 保存微调后权重 ───────────────────────────────────────
    save_models_dir = osp.join(output_dir, 'save_models')
    os.makedirs(save_models_dir, exist_ok=True)
    torch.save(backbone.state_dict(),
               osp.join(save_models_dir, f'backbone-{num_iter}'))
    torch.save(estimation_network.state_dict(),
               osp.join(save_models_dir, f'estimation_network-{num_iter}'))
    # generator 保持联合训练的权重（FAS 部分不微调）
    gen_src = osp.join(joint_ckpt_dir, f'generator-{joint_iter}')
    if osp.exists(gen_src):
        import shutil
        shutil.copy2(gen_src, osp.join(save_models_dir, f'generator-{num_iter}'))

    print(f"  ✓ 微调权重已保存至: {save_models_dir}")

    # ── 微调后验证 ───────────────────────────────────────────
    _run_validation(
        dataset_name, save_models_dir, num_iter,
        test_csv, image_root, age_group, num_fas_samples, output_dir,
        use_human_age_group=use_human_age_group,
    )


def _run_validation(
    dataset_name, ckpt_dir, ckpt_iter,
    test_csv, image_root, age_group, num_fas_samples, output_dir,
    use_human_age_group=True,
):
    """调用现有验证器对指定数据集做完整验证。"""
    if not osp.exists(test_csv):
        print(f"  ⚠ 测试集 CSV 不存在: {test_csv}，跳过验证")
        return

    print(f"\n[{dataset_name}] 运行验证 (iter={ckpt_iter}, human_age_group={use_human_age_group})...")
    validator = MTLFacePrimateLiteValidator(
        checkpoint_dir=ckpt_dir,
        checkpoint_iter=ckpt_iter,
        csv_path=test_csv,
        image_root=image_root,
        age_group=age_group,
        use_human_age_group=use_human_age_group,
    )
    validator.load_models()
    validator.load_dataset()
    aifr_results = validator.validate_aifr()
    fas_results  = validator.validate_fas(
        num_samples=num_fas_samples,
        save_images=False,
    )
    result_file = osp.join(output_dir, f'validation_results_{dataset_name}.txt')
    validator.save_results(aifr_results, fas_results, output_file=osp.basename(result_file))
    # 拷贝到 output_dir
    src = osp.join(ckpt_dir, osp.basename(result_file))
    if osp.exists(src) and src != result_file:
        import shutil
        shutil.copy2(src, result_file)
    print(f"  ✓ 验证结果: {result_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='人类面孔数据集微调')
    parser.add_argument('--dataset-name',   type=str, required=True,
                        help='数据集名称：AgeDB / FGNET / CACD')
    parser.add_argument('--train-csv',      type=str, required=True)
    parser.add_argument('--test-csv',       type=str, required=True)
    parser.add_argument('--image-root',     type=str, default='./dataset')
    parser.add_argument('--joint-ckpt-dir', type=str,
                        default='./output/joint/save_models')
    parser.add_argument('--joint-iter',     type=int, default=100000)
    parser.add_argument('--output-dir',     type=str,
                        default='./output/finetune')
    parser.add_argument('--age-group',      type=int, default=5)
    parser.add_argument('--num-iter',       type=int, default=5000)
    parser.add_argument('--batch-size',     type=int, default=32)
    parser.add_argument('--lr',             type=float, default=1e-4)
    parser.add_argument('--image-size',     type=int, default=112)
    parser.add_argument('--num-workers',    type=int, default=4)
    parser.add_argument('--num-fas-samples', type=int, default=50)
    parser.add_argument('--use-human-age-group', action='store_true', default=True,
                        help='使用人类年龄分组（AgeDB/FGNET/CACD 专用），默认启用')
    parser.add_argument('--no-human-age-group', dest='use_human_age_group',
                        action='store_false',
                        help='禁用人类年龄分组，改用灵长类年龄分组')
    args = parser.parse_args()

    print('=' * 60)
    print(f'人类面孔数据集微调: {args.dataset_name}')
    print('=' * 60)

    finetune(
        dataset_name=args.dataset_name,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        image_root=args.image_root,
        joint_ckpt_dir=args.joint_ckpt_dir,
        joint_iter=args.joint_iter,
        output_dir=args.output_dir,
        age_group=args.age_group,
        num_iter=args.num_iter,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
        num_workers=args.num_workers,
        num_fas_samples=args.num_fas_samples,
        use_human_age_group=args.use_human_age_group,
    )

