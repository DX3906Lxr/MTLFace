"""
MTLFace模型验证脚本
使用训练好的权重在数据集上进行验证和测试

注意：本脚本使用官方MTLFace代码进行验证
- backbone: 官方的AIFR模型
- estimation_network: 官方的年龄估计网络
- generator: 官方的FAS生成器
"""
import torch
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import sys
import os
import os.path as osp
from tqdm import tqdm
import pandas as pd

# 导入官方代码模块
sys.path.insert(0, osp.join(osp.dirname(__file__), 'official_repo'))

from official_repo.backbone.aifr import backbone_dict, AgeEstimationModule
from official_repo.head.cosface import CosFace
from official_repo.common.ops import load_network, get_dex_age, age2group
from official_repo.common.networks import AgingModule

# 导入自定义数据集
from train_dataset import MFDTrainDataset


def _build_probe_gallery(labels, age_groups, seed=42):
    """
    标准 Probe/Gallery 分离协议：
    - 对每个跨年龄 ID，每个年龄组随机抽 1 张作 probe
    - 其余所有样本（含单一年龄组 ID）作 gallery
    - probe 本身不进入 gallery（避免自匹配）
    返回: probe_indices (list[int]), gallery_mask (BoolTensor, shape N)
    """
    rng = np.random.default_rng(seed)
    age_groups_long = age_groups.long() if age_groups.dtype != torch.long else age_groups
    N = len(labels)
    probe_set = set()

    unique_labels = labels.unique().tolist()
    for uid in unique_labels:
        uid_idx = (labels == uid).nonzero(as_tuple=True)[0].tolist()
        uid_groups = age_groups_long[uid_idx]
        unique_grps = uid_groups.unique().tolist()
        if len(unique_grps) < 2:
            continue  # 单一年龄组 ID 不作 probe
        for grp in unique_grps:
            grp_idx = [uid_idx[k] for k, g in enumerate(uid_groups.tolist()) if g == grp]
            chosen = int(rng.choice(grp_idx))
            probe_set.add(chosen)

    probe_indices = sorted(probe_set)
    gallery_mask = torch.ones(N, dtype=torch.bool)
    for pi in probe_indices:
        gallery_mask[pi] = False  # probe 本身不在 gallery 中

    return probe_indices, gallery_mask


def compute_accuracy(embeddings, labels, age_groups):
    """
    跨年龄段 Closed-set Top-1 Accuracy（标准 Probe/Gallery 分离）:
    - Probe: 每个跨年龄 ID 每个年龄组随机抽 1 张
    - Gallery: 其余所有样本（probe 本身除外）
    - 在 gallery 中找与 probe 年龄组不同的最近邻，判断 ID 是否一致
    上界 = 100%，能真正区分模型好坏。
    返回 (accuracy, valid_count)。
    """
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
    """
    跨年龄段 TAR @ FAR=0.1%:
    正对：同 ID、不同年龄组
    负对：不同 ID、不同年龄组
    """
    emb_norm = F.normalize(embeddings, dim=1).numpy()
    labels_np = labels.numpy()
    age_groups_np = age_groups.numpy() if isinstance(age_groups, torch.Tensor) else np.array(age_groups)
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
    threshold_idx = max(0, min(int(np.ceil(far_threshold * len(neg_sorted))) - 1, len(neg_sorted) - 1))
    threshold = neg_sorted[threshold_idx]
    return float(np.mean(np.array(pos_scores) >= threshold))


def compute_rank1(embeddings, labels, age_groups):
    """
    跨年龄段 Rank-1 识别率（标准 Probe/Gallery 分离）:
    与 compute_accuracy 逻辑完全相同，复用其实现。
    返回 (rank1, valid_count)。
    """
    return compute_accuracy(embeddings, labels, age_groups)


class MTLFaceValidator:
    """MTLFace模型验证器"""
    
    def __init__(self, checkpoint_dir, checkpoint_iter, csv_path, image_root, age_group=3):
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_iter = checkpoint_iter
        self.csv_path = csv_path
        self.image_root = image_root
        self.age_group = age_group
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"使用设备: {self.device}")
        print(f"加载检查点: {checkpoint_dir}, 迭代: {checkpoint_iter}")
        
    def load_models(self):
        """加载训练好的模型"""
        print("\n加载模型...")
        
        # 加载backbone
        self.backbone = backbone_dict['ir50'](input_size=112)
        backbone_path = osp.join(self.checkpoint_dir, f'backbone-{self.checkpoint_iter}')
        self.backbone.load_state_dict(load_network(backbone_path))
        self.backbone = self.backbone.to(self.device)
        self.backbone.eval()
        print(f"✓ 加载backbone: {backbone_path}")
        
        # 加载age estimation network
        self.estimation_network = AgeEstimationModule(input_size=112, age_group=self.age_group)
        estimation_path = osp.join(self.checkpoint_dir, f'estimation_network-{self.checkpoint_iter}')
        self.estimation_network.load_state_dict(load_network(estimation_path))
        self.estimation_network = self.estimation_network.to(self.device)
        self.estimation_network.eval()
        print(f"✓ 加载estimation_network: {estimation_path}")
        
        # 加载generator (FAS)
        self.generator = AgingModule(age_group=self.age_group)
        generator_path = osp.join(self.checkpoint_dir, f'generator-{self.checkpoint_iter}')
        self.generator.load_state_dict(load_network(generator_path))
        self.generator = self.generator.to(self.device)
        self.generator.eval()
        print(f"✓ 加载generator: {generator_path}")
        
        print("模型加载完成！\n")
        
    def load_dataset(self):
        """加载数据集"""
        print("加载数据集...")
        
        transform = transforms.Compose([
            transforms.Resize([112, 112]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, ], std=[0.5, ])
        ])
        
        self.dataset = MFDTrainDataset(
            csv_path=self.csv_path,
            image_root=self.image_root,
            transforms=transform
        )
        
        self.dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        print(f"数据集加载完成！\n")
        
    def validate_aifr(self):
        """验证AIFR（人脸识别和年龄估计）"""
        print("=" * 60)
        print("验证 AIFR (Age-Invariant Face Recognition)")
        print("=" * 60)
        
        all_embeddings = []
        all_labels = []
        all_ages_pred = []
        all_ages_true = []
        all_groups_pred = []
        all_groups_true = []
        
        with torch.no_grad():
            for images, labels, ages, genders in tqdm(self.dataloader, desc="提取特征"):
                images = images.to(self.device)
                
                # 提取特征
                embedding, x_id, x_age = self.backbone(images, return_age=True)
                
                # 年龄估计
                x_age_pred, x_group_pred = self.estimation_network(x_age)
                age_pred = get_dex_age(x_age_pred)
                group_pred = torch.argmax(x_group_pred, dim=1)
                
                # 真实年龄组
                group_true = age2group(ages, age_group=self.age_group)
                
                all_embeddings.append(embedding.cpu())
                all_labels.append(labels)
                all_ages_pred.append(age_pred.cpu())
                all_ages_true.append(ages)
                all_groups_pred.append(group_pred.cpu())
                all_groups_true.append(group_true)
        
        # 合并结果
        all_embeddings = torch.cat(all_embeddings, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_ages_pred = torch.cat(all_ages_pred, dim=0)
        all_ages_true = torch.cat(all_ages_true, dim=0)
        all_groups_pred = torch.cat(all_groups_pred, dim=0)
        all_groups_true = torch.cat(all_groups_true, dim=0)
        
        # 计算指标
        print("\n" + "=" * 60)
        print("AIFR 验证结果")
        print("=" * 60)
        
        # 1. 年龄估计MAE
        age_mae = torch.abs(all_ages_pred - all_ages_true).mean().item()
        print(f"\n1. 年龄估计 (Age Estimation):")
        print(f"   MAE (平均绝对误差): {age_mae:.2f} 岁")
        
        # 2. 年龄组分类准确率
        group_acc = (all_groups_pred == all_groups_true).float().mean().item()
        print(f"\n2. 年龄组分类 (Age Group Classification):")
        print(f"   准确率: {group_acc * 100:.2f}%")
        
        # 每个年龄组的准确率
        print(f"\n   各年龄组准确率:")
        for i in range(self.age_group):
            mask = all_groups_true == i
            if mask.sum() > 0:
                acc = (all_groups_pred[mask] == all_groups_true[mask]).float().mean().item()
                count = mask.sum().item()
                print(f"     组{i}: {acc * 100:.2f}% ({count}张图片)")
        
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
                embeddings = all_embeddings[mask]
                # 计算余弦相似度
                embeddings_norm = F.normalize(embeddings, dim=1)
                sim_matrix = torch.mm(embeddings_norm, embeddings_norm.t())
                # 只取上三角（不包括对角线）
                sim_values = sim_matrix[torch.triu(torch.ones_like(sim_matrix), diagonal=1) == 1]
                intra_class_sims.extend(sim_values.tolist())
        
        if len(intra_class_sims) > 0:
            print(f"   同一身份特征相似度: {np.mean(intra_class_sims):.4f} ± {np.std(intra_class_sims):.4f}")
        
        # 5. Accuracy (跨年龄段，仅跨年龄 ID)
        print(f"\n5. 人脸识别 Accuracy (跨年龄段 Cross-Age Top-1，仅跨年龄ID):")
        acc, acc_valid = compute_accuracy(all_embeddings, all_labels, all_groups_true)
        if np.isnan(acc):
            print(f"   Accuracy: N/A (无跨年龄样本)")
        else:
            print(f"   Accuracy: {acc * 100:.2f}%  (valid queries: {acc_valid})")

        # 6. TAR@FAR=0.1%（跨年龄段）
        print(f"\n6. TAR @ FAR=0.1% (跨年龄段 Verification):")
        tar = compute_tar_at_far(all_embeddings, all_labels, all_groups_true, far_threshold=0.001)
        if np.isnan(tar):
            print(f"   TAR@FAR=0.1%: N/A (跨年龄正对不足)")
        else:
            print(f"   TAR@FAR=0.1%: {tar * 100:.2f}%")

        # 7. Rank-1（跨年龄段，仅跨年龄 ID）
        print(f"\n7. Rank-1 识别率 (跨年龄段 Cross-Age Retrieval，仅跨年龄ID):")
        rank1, rank1_valid = compute_rank1(all_embeddings, all_labels, all_groups_true)
        if np.isnan(rank1):
            print(f"   Rank-1: N/A (无跨年龄样本)")
        else:
            print(f"   Rank-1: {rank1 * 100:.2f}%  (valid queries: {rank1_valid})")
        
        return {
            'age_mae': age_mae,
            'group_acc': group_acc,
            'accuracy': acc,
            'tar_at_far': tar,
            'rank1': rank1,
            'embeddings': all_embeddings,
            'labels': all_labels,
            'ages_pred': all_ages_pred,
            'ages_true': all_ages_true,
            'groups_pred': all_groups_pred,
            'groups_true': all_groups_true
        }
    
    def validate_fas(self, num_samples=100, save_images=True):
        """验证FAS（人脸年龄合成）"""
        print("\n" + "=" * 60)
        print("验证 FAS (Face Age Synthesis)")
        print("=" * 60)
        
        # 创建保存目录
        if save_images:
            save_dir = osp.join(self.checkpoint_dir, f'synthesized_images_{self.checkpoint_iter}')
            os.makedirs(save_dir, exist_ok=True)
            print(f"合成图片将保存到: {save_dir}\n")
        
        # 随机选择一些样本进行年龄合成
        indices = np.random.choice(len(self.dataset), min(num_samples, len(self.dataset)), replace=False)
        
        id_losses = []
        age_accuracies = []
        
        with torch.no_grad():
            for sample_idx, idx in enumerate(tqdm(indices, desc="年龄合成测试")):
                img, label, age, gender = self.dataset[idx]
                original_id = self.dataset.ids[idx]  # 获取原始ID
                img = img.unsqueeze(0).to(self.device)
                
                # 提取原始特征
                x_1, x_2, x_3, x_4, x_5, x_id_orig, x_age_orig = self.backbone(
                    img, return_shortcuts=True
                )
                embedding_orig = self.backbone.output_layer(x_id_orig)
                
                # 保存原始图片和所有年龄组的合成结果
                if save_images:
                    from torchvision.utils import save_image
                    
                    # 创建一行图片：原始 + 各年龄组合成
                    images_to_save = [img]
                    
                    for target_group in range(self.age_group):
                        target_label = torch.tensor([target_group]).to(self.device)
                        
                        # 生成目标年龄的人脸
                        synthesized = self.generator(
                            img, x_1, x_2, x_3, x_4, x_5, x_id_orig, x_age_orig,
                            condition=target_label
                        )
                        images_to_save.append(synthesized)
                        
                        # 提取合成后的特征（用于计算指标）
                        _, x_id_synth, x_age_synth = self.backbone(synthesized, return_age=True)
                        
                        # 计算身份保持损失
                        id_loss = F.mse_loss(x_id_orig, x_id_synth).item()
                        id_losses.append(id_loss)
                        
                        # 预测合成后的年龄组
                        _, x_group_synth = self.estimation_network(x_age_synth)
                        group_pred = torch.argmax(x_group_synth, dim=1).item()
                        age_accuracies.append(group_pred == target_group)
                    
                    # 保存拼接图片
                    images_grid = torch.cat(images_to_save, dim=0)
                    save_path = osp.join(save_dir, f'sample_{sample_idx:03d}_id{original_id}_age{age:.1f}.jpg')
                    save_image(images_grid * 0.5 + 0.5, save_path, nrow=self.age_group + 1)
                
                else:
                    # 不保存图片，只计算指标
                    for target_group in range(self.age_group):
                        target_label = torch.tensor([target_group]).to(self.device)
                        
                        # 生成目标年龄的人脸
                        synthesized = self.generator(
                            img, x_1, x_2, x_3, x_4, x_5, x_id_orig, x_age_orig,
                            condition=target_label
                        )
                        
                        # 提取合成后的特征
                        _, x_id_synth, x_age_synth = self.backbone(synthesized, return_age=True)
                        
                        # 计算身份保持损失
                        id_loss = F.mse_loss(x_id_orig, x_id_synth).item()
                        id_losses.append(id_loss)
                        
                        # 预测合成后的年龄组
                        _, x_group_synth = self.estimation_network(x_age_synth)
                        group_pred = torch.argmax(x_group_synth, dim=1).item()
                        age_accuracies.append(group_pred == target_group)
        
        print(f"\n1. 身份保持 (Identity Preservation):")
        print(f"   平均身份损失: {np.mean(id_losses):.4f} ± {np.std(id_losses):.4f}")
        
        print(f"\n2. 年龄转换准确率 (Age Transformation Accuracy):")
        print(f"   准确率: {np.mean(age_accuracies) * 100:.2f}%")
        
        print(f"\n3. 测试样本数:")
        print(f"   原始图片: {num_samples}")
        print(f"   合成图片: {num_samples * self.age_group}")
        
        if save_images:
            print(f"\n4. 合成图片已保存到:")
            print(f"   {save_dir}")
            print(f"   共 {num_samples} 张拼接图片")
        
        return {
            'id_loss_mean': np.mean(id_losses),
            'id_loss_std': np.std(id_losses),
            'age_acc': np.mean(age_accuracies),
            'save_dir': save_dir if save_images else None
        }
    
    def save_results(self, aifr_results, fas_results, output_file='validation_results.txt'):
        """保存验证结果"""
        output_path = osp.join(self.checkpoint_dir, output_file)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("MTLFace 模型验证报告\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"检查点: {self.checkpoint_dir}\n")
            f.write(f"迭代次数: {self.checkpoint_iter}\n")
            f.write(f"数据集: {self.csv_path}\n")
            f.write(f"总样本数: {len(self.dataset)}\n")
            f.write(f"年龄组数: {self.age_group}\n\n")
            
            f.write("=" * 60 + "\n")
            f.write("AIFR 验证结果\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"年龄估计MAE: {aifr_results['age_mae']:.2f} 岁\n")
            f.write(f"年龄组分类准确率: {aifr_results['group_acc'] * 100:.2f}%\n")
            acc_val = aifr_results['accuracy']
            f.write(f"人脸识别Accuracy (跨年龄段 Cross-Age Top-1，仅跨年龄ID): {acc_val * 100:.2f}%\n" if not np.isnan(acc_val) else "人脸识别Accuracy (跨年龄段): N/A\n")
            tar_val = aifr_results['tar_at_far']
            tar_str = f"{tar_val * 100:.2f}%" if not np.isnan(tar_val) else "N/A"
            f.write(f"TAR@FAR=0.1% (跨年龄段): {tar_str}\n")
            rank1_val = aifr_results['rank1']
            rank1_str = f"{rank1_val * 100:.2f}%" if not np.isnan(rank1_val) else "N/A"
            f.write(f"Rank-1识别率 (跨年龄段): {rank1_str}\n\n")
            
            f.write("=" * 60 + "\n")
            f.write("FAS 验证结果\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"平均身份损失: {fas_results['id_loss_mean']:.4f} ± {fas_results['id_loss_std']:.4f}\n")
            f.write(f"年龄转换准确率: {fas_results['age_acc'] * 100:.2f}%\n")
        
        print(f"\n验证结果已保存到: {output_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='MTLFace模型验证')
    parser.add_argument('--checkpoint_dir', type=str, default='./output_mtlface/save_models',
                        help='检查点目录')
    parser.add_argument('--checkpoint_iter', type=int, default=36000,
                        help='检查点迭代次数')
    parser.add_argument('--csv_path', type=str, default='./7467318/MFD_metadatas.csv',
                        help='数据集CSV路径')
    parser.add_argument('--image_root', type=str, default='./7467318',
                        help='图片根目录')
    parser.add_argument('--age_group', type=int, default=3,
                        help='年龄组数量')
    parser.add_argument('--num_fas_samples', type=int, default=100,
                        help='FAS测试样本数')
    parser.add_argument('--save_images', action='store_true', default=True,
                        help='是否保存合成的图片')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("MTLFace 模型验证")
    print("=" * 60)
    
    # 创建验证器
    validator = MTLFaceValidator(
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_iter=args.checkpoint_iter,
        csv_path=args.csv_path,
        image_root=args.image_root,
        age_group=args.age_group
    )
    
    # 加载模型和数据
    validator.load_models()
    validator.load_dataset()
    
    # 验证AIFR
    aifr_results = validator.validate_aifr()
    
    # 验证FAS
    fas_results = validator.validate_fas(num_samples=args.num_fas_samples, save_images=args.save_images)
    
    # 保存结果
    validator.save_results(aifr_results, fas_results)
    
    print("\n" + "=" * 60)
    print("验证完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()

