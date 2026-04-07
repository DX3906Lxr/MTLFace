#!/usr/bin/env python
"""
快速测试预处理效果 - 处理几张图片并可视化
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'arcface_torch'))

import cv2
import numpy as np
from PIL import Image
from dataset_csv_primateface import PrimateFaceAligner
import argparse

def test_preprocessing(image_path, primateface_dir, point_scheme='A-2'):
    """测试单张图片的预处理效果"""
    
    # 初始化对齐器
    print("初始化PrimateFace对齐器...")
    aligner = PrimateFaceAligner(
        det_config=f"{primateface_dir}/PF_DINOv2_7235_cascade-rcnn_r101_fpn_1x_coco.py",
        det_checkpoint=f"{primateface_dir}/best_coco_bbox_mAP_epoch_9.pth",
        pose_config=f"{primateface_dir}/primateface_68_td-hm_hrnetv2-w18_dark-8xb32-60e_coco-wholebody-face-256x256.py",
        pose_checkpoint=f"{primateface_dir}/best_NME_epoch_169.pth",
        device='cuda:0',
        bbox_thr=0.5,
        kpt_thr=0.6,
        nms_thr=0.5,
        use_5_points=True,
        point_scheme=point_scheme
    )
    
    # 读取图片
    print(f"\n读取图片: {image_path}")
    img = Image.open(image_path).convert('RGB')
    img_np = np.array(img)
    
    print(f"原始图片尺寸: {img_np.shape}")
    
    # 预处理
    print("\n开始预处理...")
    aligned_face, success = aligner.detect_and_align(img)
    
    if success:
        print("✓ 预处理成功!")
    else:
        print("⚠️  预处理失败 (使用fallback)")
    
    print(f"对齐后图片尺寸: {aligned_face.shape}")
    
    # 保存结果
    output_dir = os.path.dirname(image_path)
    basename = os.path.basename(image_path)
    name, ext = os.path.splitext(basename)
    
    # 保存原图
    original_path = os.path.join(output_dir, f"{name}_original{ext}")
    cv2.imwrite(original_path, cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
    
    # 保存对齐后的图片
    aligned_path = os.path.join(output_dir, f"{name}_aligned_{point_scheme}{ext}")
    cv2.imwrite(aligned_path, cv2.cvtColor(aligned_face, cv2.COLOR_RGB2BGR))
    
    # 创建对比图
    # 将原图resize到相同高度以便对比
    h_target = 300
    h_orig, w_orig = img_np.shape[:2]
    w_target = int(w_orig * h_target / h_orig)
    img_resized = cv2.resize(img_np, (w_target, h_target))
    
    # 将对齐后的图片放大到相同高度
    aligned_large = cv2.resize(aligned_face, (h_target, h_target))
    
    # 并排显示
    comparison = np.hstack([img_resized, aligned_large])
    
    # 添加文字标注
    comparison_bgr = cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR)
    cv2.putText(comparison_bgr, "Original", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(comparison_bgr, f"Aligned ({point_scheme})", (w_target + 10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # 在对齐后的图片上画眼睛位置参考线
    # 标准模板中眼睛的Y坐标约为51.6
    eye_y = int(51.6 * h_target / 112)
    cv2.line(comparison_bgr, (w_target, eye_y), (w_target + h_target, eye_y), 
             (0, 0, 255), 1)
    cv2.putText(comparison_bgr, "Eye line", (w_target + 10, eye_y - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    
    comparison_path = os.path.join(output_dir, f"{name}_comparison_{point_scheme}.jpg")
    cv2.imwrite(comparison_path, comparison_bgr)
    
    print(f"\n保存结果:")
    print(f"  原图: {original_path}")
    print(f"  对齐后: {aligned_path}")
    print(f"  对比图: {comparison_path}")
    
    print("\n请检查对比图:")
    print("  1. 眼睛是否水平 (应该在红色参考线上)")
    print("  2. 面部是否居中")
    print("  3. 是否有异常旋转")
    
    return aligned_face, success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='测试PrimateFace预处理')
    parser.add_argument('--image', type=str, required=True, help='测试图片路径')
    parser.add_argument('--primateface-dir', type=str, 
                        default='/Users/DX3906/InsightFace/1',
                        help='PrimateFace模型目录')
    parser.add_argument('--point-scheme', type=str, default='A-2',
                        choices=['A-1', 'A-2'],
                        help='5点方案')
    
    args = parser.parse_args()
    
    print("="*60)
    print("PrimateFace预处理测试")
    print("="*60)
    
    test_preprocessing(args.image, args.primateface_dir, args.point_scheme)
    
    print("\n" + "="*60)
    print("测试完成!")
    print("="*60)

