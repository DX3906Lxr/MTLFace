#!/usr/bin/env python
"""
PrimateFace 批量图像预处理脚本
用于对 7467318 数据集（灵长类）及扩展数据集进行人脸检测和对齐

用法:
    python preprocessing/preprocess.py \
        --input-root  ./7467318/Images \
        --output-root ./7467318/Images_aligned \
        --primateface-dir ./1 \
        --point-scheme A-2 \
        [--csv-path ./dataset/train_new.csv]
"""
import sys
import os

# 将 cloud_deployment 中的 arcface_torch 加入路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'cloud_deployment', 'arcface_torch'))

import cv2
import numpy as np
from PIL import Image
import argparse
from pathlib import Path
from tqdm import tqdm
import pandas as pd


def batch_preprocess(
    input_root,
    output_root,
    primateface_dir,
    point_scheme='A-2',
    csv_path=None,
    device='cuda:0',
    bbox_thr=0.5,
    kpt_thr=0.6,
    nms_thr=0.5,
):
    """批量处理数据集中的所有图片，保持原目录结构。"""

    # 动态导入对齐器（需要 arcface_torch 在 sys.path 中）
    try:
        from dataset_csv_primateface import PrimateFaceAligner
    except ImportError:
        # 尝试从 cloud_deployment 目录导入
        cd_path = os.path.join(os.path.dirname(__file__), '..', 'cloud_deployment')
        sys.path.insert(0, cd_path)
        try:
            from dataset_csv_primateface import PrimateFaceAligner
        except ImportError as e:
            raise ImportError(
                f"无法导入 PrimateFaceAligner: {e}\n"
                "请确保 cloud_deployment/arcface_torch 目录存在且包含 dataset_csv_primateface.py"
            )

    # 初始化对齐器
    print("初始化 PrimateFace 对齐器...")
    aligner = PrimateFaceAligner(
        det_config=f"{primateface_dir}/PF_DINOv2_7235_cascade-rcnn_r101_fpn_1x_coco.py",
        det_checkpoint=f"{primateface_dir}/best_coco_bbox_mAP_epoch_9.pth",
        pose_config=f"{primateface_dir}/primateface_68_td-hm_hrnetv2-w18_dark-8xb32-60e_coco-wholebody-face-256x256.py",
        pose_checkpoint=f"{primateface_dir}/best_NME_epoch_169.pth",
        device=device,
        bbox_thr=bbox_thr,
        kpt_thr=kpt_thr,
        nms_thr=nms_thr,
        use_5_points=True,
        point_scheme=point_scheme,
    )
    print(f"✓ 对齐器初始化完成 (方案: {point_scheme})")

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # 构建待处理图片列表
    if csv_path and os.path.exists(csv_path):
        print(f"\n从 CSV 文件读取图片列表: {csv_path}")
        df = pd.read_csv(csv_path)
        image_list = []
        for _, row in df.iterrows():
            individual_id = str(row['Id'])
            photo_name = row['Photo_Name']
            img_path = os.path.join(input_root, individual_id, photo_name)
            if os.path.exists(img_path):
                image_list.append((img_path, individual_id, photo_name))
        print(f"✓ 从 CSV 读取到 {len(image_list)} 张图片")
    else:
        print(f"\n扫描输入目录: {input_root}")
        input_path = Path(input_root)
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        image_list = []
        for individual_dir in sorted(input_path.iterdir()):
            if individual_dir.is_dir():
                individual_id = individual_dir.name
                for img_path in individual_dir.iterdir():
                    if img_path.suffix.lower() in image_extensions:
                        image_list.append((str(img_path), individual_id, img_path.name))
        print(f"✓ 找到 {len(image_list)} 张图片")

    # 批量处理
    success_count = 0
    failed_count = 0
    error_count = 0

    print(f"\n开始批量处理...")
    print("=" * 70)

    for img_path, individual_id, photo_name in tqdm(image_list, desc="处理进度"):
        try:
            img = Image.open(img_path).convert('RGB')
            aligned_face, success = aligner.detect_and_align(img)

            output_individual_dir = output_root / individual_id
            output_individual_dir.mkdir(parents=True, exist_ok=True)

            output_path = output_individual_dir / photo_name
            aligned_face_bgr = cv2.cvtColor(aligned_face, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path), aligned_face_bgr, [cv2.IMWRITE_JPEG_QUALITY, 100])

            if success:
                success_count += 1
            else:
                failed_count += 1

        except Exception as e:
            error_count += 1
            tqdm.write(f"✗ 处理失败: {img_path} — {e}")

    total = len(image_list)
    print("\n" + "=" * 70)
    print(f"批量处理完成！共 {total} 张图片")
    if total > 0:
        print(f"  ✓ 检测并对齐: {success_count} ({success_count / total * 100:.1f}%)")
        print(f"  ⚠ fallback对齐: {failed_count} ({failed_count / total * 100:.1f}%)")
        print(f"  ✗ 处理错误:   {error_count} ({error_count / total * 100:.1f}%)")
    print(f"输出目录: {output_root}")
    print("=" * 70)

    # 若提供了 CSV，复制到输出目录方便后续使用
    if csv_path and os.path.exists(csv_path):
        import shutil
        dest = output_root / os.path.basename(csv_path)
        shutil.copy2(csv_path, dest)
        print(f"✓ CSV 已复制至: {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='PrimateFace 批量图像预处理')
    parser.add_argument('--input-root', type=str, required=True,
                        help='原始图片根目录，子目录为个体 ID')
    parser.add_argument('--output-root', type=str, required=True,
                        help='对齐后图片输出根目录')
    parser.add_argument('--primateface-dir', type=str, default='./1',
                        help='PrimateFace 模型权重目录（含 .pth 和 .py 配置文件）')
    parser.add_argument('--point-scheme', type=str, default='A-2',
                        choices=['A-1', 'A-2'], help='5点对齐方案')
    parser.add_argument('--csv-path', type=str, default=None,
                        help='（可选）CSV 文件路径，若提供则只处理 CSV 中列出的图片')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='推理设备，如 cuda:0 或 cpu')
    parser.add_argument('--bbox-thr', type=float, default=0.5)
    parser.add_argument('--kpt-thr', type=float, default=0.6)
    parser.add_argument('--nms-thr', type=float, default=0.5)

    args = parser.parse_args()

    print("=" * 70)
    print("PrimateFace 批量预处理")
    print("=" * 70)
    print(f"输入目录 : {args.input_root}")
    print(f"输出目录 : {args.output_root}")
    print(f"模型目录 : {args.primateface_dir}")
    print(f"对齐方案 : {args.point_scheme}")
    print(f"推理设备 : {args.device}")
    if args.csv_path:
        print(f"CSV 文件 : {args.csv_path}")
    print("=" * 70)

    batch_preprocess(
        input_root=args.input_root,
        output_root=args.output_root,
        primateface_dir=args.primateface_dir,
        point_scheme=args.point_scheme,
        csv_path=args.csv_path,
        device=args.device,
        bbox_thr=args.bbox_thr,
        kpt_thr=args.kpt_thr,
        nms_thr=args.nms_thr,
    )

