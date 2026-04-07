#!/usr/bin/env python
"""
validate_model_primate_lite.py

MTLFace-Primate-Lite 模型验证脚本。
对应 training/train_aifr.sh 和 training/train_joint.sh 训练的模型。

用法:
    python validate_model_primate_lite.py \
        --checkpoint_dir  ./output/joint/save_models \
        --checkpoint_iter 100000 \
        --csv_path        ./dataset/test_new.csv \
        --image_root      ./7467318 \
        --age_group       5
"""
import os
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from common.ops import load_network, get_dex_age, age2group, human_age2group
from common.networks import AgingModule
from primate_lite.aifr_primate_lite import (
    AIResNetPrimateLite, AgeEstimationModule, backbone_dict_primate_lite
)
from train_dataset import MFDTrainDataset


def _build_probe_gallery(labels, age_groups, seed=42):
    rng = np.random.default_rng(seed)
    age_groups_long = age_groups.long() if age_groups.dtype != torch.long else age_groups
    N = len(labels)
    probe_set = set()
    for uid in labels.unique().tolist():
        uid_idx = (labels == uid).nonzero(as_tuple=True)[0].tolist()
        uid_groups = age_groups_long[uid_idx]
        unique_grps = uid_groups.unique().tolist()
        if len(unique_grps) < 2:
            continue
        for grp in unique_grps:
            grp_idx = [uid_idx[k] for k, g in enumerate(uid_groups.tolist()) if g == grp]
            probe_set.add(int(rng.choice(grp_idx)))
    probe_indices = sorted(probe_set)
    gallery_mask = torch.ones(N, dtype=torch.bool)
    for pi in probe_indices:
        gallery_mask[pi] = False
    return probe_indices, gallery_mask


def compute_accuracy(embeddings, labels, age_groups):
    age_groups_long = age_groups.long() if age_groups.dtype != torch.long else age_groups
    emb_norm = F.normalize(embeddings, dim=1)
    probe_indices, gallery_mask = _build_probe_gallery(labels, age_groups_long)
    if not probe_indices:
        return float('nan'), 0
    gallery_idx = gallery_mask.nonzero(as_tuple=True)[0]
    emb_gallery = emb_norm[gallery_idx]
    labels_gallery = labels[gallery_idx]
    groups_gallery = age_groups_long[gallery_idx]
    correct = 0
    for pi in probe_indices:
        probe_grp = age_groups_long[pi].item()
        diff_age = (groups_gallery != probe_grp)
        if diff_age.sum() == 0:
            continue
        sim = torch.mv(emb_gallery, emb_norm[pi])
        sim[~diff_age] = -2.0
        top1 = sim.argmax().item()
        if labels_gallery[top1] == labels[pi]:
            correct += 1
    valid = len(probe_indices)
    return correct / valid if valid > 0 else float('nan'), valid


def compute_tar_at_far(embeddings, labels, age_groups, far_threshold=0.001):
    emb_norm = F.normalize(embeddings, dim=1).numpy()
    labels_np = labels.numpy()
    age_groups_np = (
        age_groups.numpy() if isinstance(age_groups, torch.Tensor) else np.array(age_groups)
    )
    N = len(labels_np)
    rng = np.random.default_rng(42)
    unique_ids = np.unique(labels_np)
    pos_pairs = []
    for uid in unique_ids:
        idx = np.where(labels_np == uid)[0]
        if len(idx) < 2:
            continue
        for ii in range(len(idx)):
            for jj in range(ii + 1, len(idx)):
                if age_groups_np[idx[ii]] != age_groups_np[idx[jj]]:
                    pos_pairs.append((idx[ii], idx[jj]))
    if not pos_pairs:
        return float('nan')
    pos_pairs = np.array(pos_pairs)
    if len(pos_pairs) > 200000:
        sel = rng.choice(len(pos_pairs), 200000, replace=False)
        pos_pairs = pos_pairs[sel]
    pos_scores = [float(np.dot(emb_norm[i], emb_norm[j])) for i, j in pos_pairs]
    num_neg = min(200000, len(pos_scores) * 10)
    neg_scores = []
    attempts = 0
    while len(neg_scores) < num_neg and attempts < num_neg * 20:
        i, j = rng.integers(0, N, size=2)
        if labels_np[i] != labels_np[j] and age_groups_np[i] != age_groups_np[j]:
            neg_scores.append(float(np.dot(emb_norm[i], emb_norm[j])))
        attempts += 1
    if not pos_scores or not neg_scores:
        return float('nan')
    neg_sorted = np.sort(np.array(neg_scores))[::-1]
    threshold_idx = max(0, min(int(np.ceil(far_threshold * len(neg_sorted))) - 1,
                               len(neg_sorted) - 1))
    threshold = neg_sorted[threshold_idx]
    return float(np.mean(np.array(pos_scores) >= threshold))


def compute_rank1(embeddings, labels, age_groups):
    return compute_accuracy(embeddings, labels, age_groups)


class MTLFacePrimateLiteValidator:
    def __init__(self, checkpoint_dir, checkpoint_iter, csv_path, image_root,
                 age_group=5, use_human_age_group=False):
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_iter = checkpoint_iter
        self.csv_path = csv_path
        self.image_root = image_root
        self.age_group = age_group
        # use_human_age_group=True 时使用人类年龄分组（AgeDB/FGNET/CACD 验证专用）
        # use_human_age_group=False 时使用灵长类年龄分组（默认）
        self.use_human_age_group = use_human_age_group
        self._age2group_fn = human_age2group if use_human_age_group else age2group
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        print(f"加载检查点: {checkpoint_dir}, 迭代: {checkpoint_iter}")
        print(f"年龄分组模式: {'人类 (human_age2group)' if use_human_age_group else '灵长类 (age2group)'}")

    def load_models(self):
        print("\n加载模型...")
        self.backbone = backbone_dict_primate_lite['ir50'](input_size=112)
        bb_path = osp.join(self.checkpoint_dir, f'backbone-{self.checkpoint_iter}')
        self.backbone.load_state_dict(load_network(bb_path))
        self.backbone = self.backbone.to(self.device).eval()
        print(f"✓ backbone: {bb_path}")

        self.estimation_network = AgeEstimationModule(
            input_size=112, age_group=self.age_group
        )
        est_path = osp.join(self.checkpoint_dir, f'estimation_network-{self.checkpoint_iter}')
        self.estimation_network.load_state_dict(load_network(est_path))
        self.estimation_network = self.estimation_network.to(self.device).eval()
        print(f"✓ estimation_network: {est_path}")

        self.generator = AgingModule(age_group=self.age_group)
        gen_path = osp.join(self.checkpoint_dir, f'generator-{self.checkpoint_iter}')
        if osp.exists(gen_path):
            self.generator.load_state_dict(load_network(gen_path))
            print(f"✓ generator: {gen_path}")
        else:
            print(f"⚠ generator 权重未找到: {gen_path}，跳过")
        self.generator = self.generator.to(self.device).eval()
        print("模型加载完成!\n")

    def load_dataset(self):
        print("加载数据集...")
        transform = transforms.Compose([
            transforms.Resize([112, 112]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        self.dataset = MFDTrainDataset(
            csv_path=self.csv_path,
            image_root=self.image_root,
            transforms=transform,
        )
        self.dataloader = torch.utils.data.DataLoader(
            self.dataset, batch_size=32, shuffle=False,
            num_workers=4, pin_memory=True,
        )
        print(f"数据集加载完成! 共 {len(self.dataset)} 张图片\n")

    def validate_aifr(self):
        print("=" * 60)
        print("验证 AIFR")
        print("=" * 60)
        all_embeddings, all_labels = [], []
        all_ages_pred, all_ages_true = [], []
        all_groups_pred, all_groups_true = [], []

        with torch.no_grad():
            for images, labels, ages, genders in tqdm(self.dataloader, desc="提取特征"):
                images = images.to(self.device)
                embedding, x_id, x_age = self.backbone(images, return_age=True)
                x_age_pred, x_group_pred = self.estimation_network(x_age)
                age_pred = get_dex_age(x_age_pred)
                group_pred = torch.argmax(x_group_pred, dim=1)
                group_true = self._age2group_fn(ages, age_group=self.age_group)
                all_embeddings.append(embedding.cpu())
                all_labels.append(labels)
                all_ages_pred.append(age_pred.cpu())
                all_ages_true.append(ages)
                all_groups_pred.append(group_pred.cpu())
                all_groups_true.append(group_true)

        all_embeddings  = torch.cat(all_embeddings, 0)
        all_labels      = torch.cat(all_labels, 0)
        all_ages_pred   = torch.cat(all_ages_pred, 0)
        all_ages_true   = torch.cat(all_ages_true, 0)
        all_groups_pred = torch.cat(all_groups_pred, 0)
        all_groups_true = torch.cat(all_groups_true, 0)

        age_mae   = torch.abs(all_ages_pred - all_ages_true).mean().item()
        group_acc = (all_groups_pred == all_groups_true).float().mean().item()
        acc, acc_valid = compute_accuracy(all_embeddings, all_labels, all_groups_true)
        tar  = compute_tar_at_far(all_embeddings, all_labels, all_groups_true)
        rank1, rank1_valid = compute_rank1(all_embeddings, all_labels, all_groups_true)

        # 计算指标
        print("\n" + "=" * 60)
        print("AIFR 验证结果")
        print("=" * 60)

        # 1. 年龄估计MAE
        print(f"\n1. 年龄估计 (Age Estimation):")
        print(f"   MAE (平均绝对误差): {age_mae:.2f} 岁")

        # 2. 年龄组分类准确率
        print(f"\n2. 年龄组分类 (Age Group Classification):")
        print(f"   准确率: {group_acc * 100:.2f}%")

        # 每个年龄组的准确率
        print(f"\n   各年龄组准确率:")
        for i in range(self.age_group):
            mask = all_groups_true == i
            if mask.sum() > 0:
                grp_acc = (all_groups_pred[mask] == all_groups_true[mask]).float().mean().item()
                count = mask.sum().item()
                print(f"     组{i}: {grp_acc * 100:.2f}% ({count}张图片)")

        # 3. 特征分布统计
        print(f"\n3. 特征向量统计:")
        print(f"   特征维度: {all_embeddings.shape[1]}")
        print(f"   特征范数均值: {torch.norm(all_embeddings, dim=1).mean().item():.4f}")
        print(f"   特征范数标准差: {torch.norm(all_embeddings, dim=1).std().item():.4f}")

        # 4. 同一身份的特征相似度
        print(f"\n4. 身份识别能力:")
        unique_labels = torch.unique(all_labels)
        intra_class_sims = []
        for label in unique_labels[:50]:  # 只计算前50个身份，避免太慢
            mask = all_labels == label
            if mask.sum() > 1:
                embeddings_sub = all_embeddings[mask]
                embeddings_norm = F.normalize(embeddings_sub, dim=1)
                sim_matrix = torch.mm(embeddings_norm, embeddings_norm.t())
                sim_values = sim_matrix[torch.triu(torch.ones_like(sim_matrix), diagonal=1) == 1]
                intra_class_sims.extend(sim_values.tolist())
        if len(intra_class_sims) > 0:
            print(f"   同一身份特征相似度: {np.mean(intra_class_sims):.4f} ± {np.std(intra_class_sims):.4f}")

        # 5. Accuracy (跨年龄段，仅跨年龄 ID)
        print(f"\n5. 人脸识别 Accuracy (跨年龄段 Cross-Age Top-1，仅跨年龄ID):")
        if np.isnan(acc):
            print(f"   Accuracy: N/A (无跨年龄样本)")
        else:
            print(f"   Accuracy: {acc * 100:.2f}%  (valid queries: {acc_valid})")

        # 6. TAR@FAR=0.1%（跨年龄段）
        print(f"\n6. TAR @ FAR=0.1% (跨年龄段 Verification):")
        if np.isnan(tar):
            print(f"   TAR@FAR=0.1%: N/A (跨年龄正对不足)")
        else:
            print(f"   TAR@FAR=0.1%: {tar * 100:.2f}%")

        # 7. Rank-1（跨年龄段，仅跨年龄 ID）
        print(f"\n7. Rank-1 识别率 (跨年龄段 Cross-Age Retrieval，仅跨年龄ID):")
        if np.isnan(rank1):
            print(f"   Rank-1: N/A (无跨年龄样本)")
        else:
            print(f"   Rank-1: {rank1 * 100:.2f}%  (valid queries: {rank1_valid})")

        return dict(age_mae=age_mae, group_acc=group_acc, accuracy=acc,
                    tar_at_far=tar, rank1=rank1,
                    embeddings=all_embeddings, labels=all_labels,
                    ages_pred=all_ages_pred, ages_true=all_ages_true,
                    groups_pred=all_groups_pred, groups_true=all_groups_true)

    def validate_fas(self, num_samples=100, save_images=True):
        print("\n" + "=" * 60)
        print("验证 FAS")
        print("=" * 60)
        if num_samples == 0:
            return dict(id_loss_mean=float('nan'), id_loss_std=float('nan'),
                        age_acc=float('nan'), save_dir=None)

        save_dir = None
        if save_images:
            save_dir = osp.join(self.checkpoint_dir,
                                f'synthesized_images_{self.checkpoint_iter}')
            os.makedirs(save_dir, exist_ok=True)

        indices = np.random.choice(
            len(self.dataset), min(num_samples, len(self.dataset)), replace=False
        )
        id_losses, age_accs = [], []

        with torch.no_grad():
            for sample_idx, idx in enumerate(tqdm(indices, desc="FAS 验证")):
                img, label, age, gender = self.dataset[idx]
                img = img.unsqueeze(0).to(self.device)
                x_1, x_2, x_3, x_4, x_5, x_id_orig, x_age_orig = \
                    self.backbone(img, return_shortcuts=True)

                images_to_save = [img] if save_images else None
                for target_group in range(self.age_group):
                    cond = torch.tensor([target_group]).to(self.device)
                    synth = self.generator(
                        img, x_1, x_2, x_3, x_4, x_5,
                        x_id_orig, x_age_orig, condition=cond
                    )
                    _, x_id_synth, x_age_synth = self.backbone(synth, return_age=True)
                    id_losses.append(F.mse_loss(x_id_orig, x_id_synth).item())
                    _, x_group_synth = self.estimation_network(x_age_synth)
                    age_accs.append(torch.argmax(x_group_synth, 1).item() == target_group)
                    if save_images:
                        images_to_save.append(synth)

                if save_images and save_dir:
                    from torchvision.utils import save_image
                    grid = torch.cat(images_to_save, 0)
                    save_image(
                        grid * 0.5 + 0.5,
                        osp.join(save_dir, f'sample_{sample_idx:03d}.jpg'),
                        nrow=self.age_group + 1,
                    )

        print(f"  ID 保持损失: {np.mean(id_losses):.4f} ± {np.std(id_losses):.4f}")
        print(f"  年龄转换准确率: {np.mean(age_accs) * 100:.2f}%")
        return dict(id_loss_mean=np.mean(id_losses), id_loss_std=np.std(id_losses),
                    age_acc=np.mean(age_accs), save_dir=save_dir)

    def save_results(self, aifr_results, fas_results,
                     output_file='validation_results.txt'):
        path = osp.join(self.checkpoint_dir, output_file)
        with open(path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("MTLFace-Primate-Lite 验证报告\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"检查点: {self.checkpoint_dir}\n")
            f.write(f"迭代:   {self.checkpoint_iter}\n")
            f.write(f"数据集: {self.csv_path}\n")
            f.write(f"样本数: {len(self.dataset)}\n")
            f.write(f"年龄组: {self.age_group}\n")
            mode = '人类 (human_age2group)' if self.use_human_age_group else '灵长类 (age2group)'
            f.write(f"分组模式: {mode}\n\n")
            f.write("=" * 60 + "\n")
            f.write("AIFR 验证结果\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"年龄估计MAE: {aifr_results['age_mae']:.2f} 岁\n")
            f.write(f"年龄组分类准确率: {aifr_results['group_acc'] * 100:.2f}%\n")
            acc = aifr_results['accuracy']
            f.write(f"人脸识别Accuracy (跨年龄段 Cross-Age Top-1，仅跨年龄ID): {acc * 100:.2f}%\n" if not np.isnan(acc)
                    else "人脸识别Accuracy (跨年龄段): N/A\n")
            tar = aifr_results['tar_at_far']
            tar_str = f"{tar * 100:.2f}%" if not np.isnan(tar) else "N/A"
            f.write(f"TAR@FAR=0.1% (跨年龄段): {tar_str}\n")
            rank1 = aifr_results['rank1']
            rank1_str = f"{rank1 * 100:.2f}%" if not np.isnan(rank1) else "N/A"
            f.write(f"Rank-1识别率 (跨年龄段): {rank1_str}\n\n")
            f.write("=" * 60 + "\n")
            f.write("FAS 验证结果\n")
            f.write("=" * 60 + "\n\n")
            fl = fas_results['id_loss_mean']
            fa = fas_results['age_acc']
            f.write(f"平均身份损失: {fl:.4f} ± {fas_results['id_loss_std']:.4f}\n" if not np.isnan(fl) else "平均身份损失: N/A\n")
            f.write(f"年龄转换准确率: {fa * 100:.2f}%\n" if not np.isnan(fa)
                    else "年龄转换准确率: N/A\n")
        print(f"\n验证结果已保存: {path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='MTLFace-Primate-Lite 模型验证')
    parser.add_argument('--checkpoint_dir',  type=str,
                        default='./output/joint/save_models')
    parser.add_argument('--checkpoint_iter', type=int, default=100000)
    parser.add_argument('--csv_path',        type=str,
                        default='./dataset/test_new.csv')
    parser.add_argument('--image_root',      type=str, default='./7467318')
    parser.add_argument('--age_group',       type=int, default=5)
    parser.add_argument('--num_fas_samples', type=int, default=100)
    parser.add_argument('--save_images',     action='store_true', default=True)
    parser.add_argument('--use_human_age_group', action='store_true', default=False,
                        help='使用人类年龄分组（AgeDB/FGNET/CACD 验证时启用），'
                             '否则使用灵长类年龄分组（默认）')
    args = parser.parse_args()

    print("=" * 60)
    print("MTLFace-Primate-Lite 模型验证")
    print("=" * 60)

    v = MTLFacePrimateLiteValidator(
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_iter=args.checkpoint_iter,
        csv_path=args.csv_path,
        image_root=args.image_root,
        age_group=args.age_group,
        use_human_age_group=args.use_human_age_group,
    )
    v.load_models()
    v.load_dataset()
    aifr = v.validate_aifr()
    fas  = v.validate_fas(
        num_samples=args.num_fas_samples,
        save_images=args.save_images,
    )
    v.save_results(aifr, fas)
    print("\n验证完成!")


if __name__ == '__main__':
    main()

