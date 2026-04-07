#!/usr/bin/env python
"""
build_fas_dataset.py

根据以下规则，从 AIFR 训练集 (train_new.csv) 中派生出 FAS 专用的训练集和测试集：

选取逻辑（ID 互斥 + 时期互斥）：
  - 对每个个体，计算其「0~5 岁」和「12 岁以上」照片之和占该个体所有照片的比例。
  - 若该比例 ≥ 80%，则将其纳入 **FAS 训练集个体**，
    取其 0~5 岁 和 12 岁以上 的照片作为训练数据。
  - 其余个体的 5~12 岁（不含端点）照片作为 **FAS 测试集**。

输出:
  dataset/fas_train.csv  — FAS 训练集
  dataset/fas_test.csv   — FAS 测试集

用法:
  python training/build_fas_dataset.py \
      --input-csv  dataset/train_new.csv \
      --output-dir dataset \
      --young-max  5 \
      --old-min    12 \
      --threshold  0.8
"""
import argparse
import pandas as pd
import numpy as np
import os


def compute_age(df: pd.DataFrame) -> pd.DataFrame:
    """计算拍摄年龄（列名与 train_new.csv 一致）。"""
    df = df.copy()
    df['dob'] = pd.to_datetime(df['dob'])
    df['Shootdate'] = pd.to_datetime(df['Shootdate'])
    df['age'] = (df['Shootdate'] - df['dob']).dt.days / 365.25
    return df


def build_fas_splits(
    input_csv: str,
    output_dir: str,
    young_max: float = 5.0,
    old_min: float = 12.0,
    threshold: float = 0.80,
) -> None:
    """
    Parameters
    ----------
    input_csv   : 原始 CSV（含 Photo_Name, Id, Sex, dob, Shootdate ...）
    output_dir  : 输出目录
    young_max   : "幼年" 上界（含），默认 5 岁
    old_min     : "成年" 下界（含），默认 12 岁
    threshold   : 幼年+成年占比阈值，达到则纳入 FAS 训练集个体，默认 0.80
    """
    print(f"读取 CSV: {input_csv}")
    df = pd.read_csv(input_csv)
    df = compute_age(df)

    # 过滤掉年龄为负的无效样本
    df = df[df['age'] >= 0].reset_index(drop=True)
    print(f"有效样本总数: {len(df)}，个体数: {df['Id'].nunique()}")

    # 为每行打标签
    df['is_young'] = df['age'] <= young_max                       # 0 ~ young_max
    df['is_old']   = df['age'] >= old_min                         # old_min ~
    df['is_mid']   = (~df['is_young']) & (~df['is_old'])          # young_max < age < old_min

    # 按个体统计
    grp = df.groupby('Id').agg(
        total=('Photo_Name', 'count'),
        young_old=('is_young', 'sum'),  # 临时借用列，下面再加 old
    ).copy()
    grp['young_old'] = (
        df.groupby('Id')['is_young'].sum() + df.groupby('Id')['is_old'].sum()
    )
    grp['ratio'] = grp['young_old'] / grp['total']

    fas_train_ids = set(grp[grp['ratio'] >= threshold].index.tolist())
    fas_test_ids  = set(grp.index.tolist()) - fas_train_ids

    print(f"\n幼年上界 (young_max): {young_max} 岁")
    print(f"成年下界 (old_min)  : {old_min} 岁")
    print(f"纳入 FAS 训练集的阈值: {threshold * 100:.0f}%")
    print(f"FAS 训练集个体数    : {len(fas_train_ids)}")
    print(f"FAS 测试集个体数    : {len(fas_test_ids)}")

    # 构建 FAS 训练集：FAS 训练个体的幼年 + 成年照片
    fas_train_mask = (
        df['Id'].isin(fas_train_ids) & (df['is_young'] | df['is_old'])
    )
    fas_train_df = df[fas_train_mask].copy()

    # 构建 FAS 测试集：其余个体的 5~12 岁（中间时期）照片
    fas_test_mask = (
        df['Id'].isin(fas_test_ids) & df['is_mid']
    )
    fas_test_df = df[fas_test_mask].copy()

    # 删除辅助列，保留与原 CSV 相同的字段
    drop_cols = ['age', 'is_young', 'is_old', 'is_mid']
    output_cols = [c for c in df.columns if c not in drop_cols]
    fas_train_df = fas_train_df[output_cols].reset_index(drop=True)
    fas_test_df  = fas_test_df[output_cols].reset_index(drop=True)

    print(f"\nFAS 训练集样本数: {len(fas_train_df)}")
    print(f"FAS 测试集样本数 : {len(fas_test_df)}")

    # ID 互斥检验
    train_id_set = set(fas_train_df['Id'].unique())
    test_id_set  = set(fas_test_df['Id'].unique())
    overlap = train_id_set & test_id_set
    if overlap:
        print(f"⚠ 警告: {len(overlap)} 个 ID 同时出现在训练集和测试集中！")
    else:
        print("✓ ID 互斥检验通过")

    # 时期互斥检验（训练集不含中间时期，测试集不含幼年/成年）
    train_has_mid = (
        (fas_train_df['Id'].isin(fas_train_ids)) &
        fas_train_df.merge(df[['Photo_Name', 'is_mid']], on='Photo_Name')['is_mid']
    ).any() if len(fas_train_df) > 0 else False

    if train_has_mid:
        print("⚠ 警告: FAS 训练集中存在中间时期照片！")
    else:
        print("✓ 时期互斥检验通过")

    # 保存
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, 'fas_train.csv')
    test_path  = os.path.join(output_dir, 'fas_test.csv')
    fas_train_df.to_csv(train_path, index=False)
    fas_test_df.to_csv(test_path, index=False)

    print(f"\n已保存:")
    print(f"  FAS 训练集 → {train_path}")
    print(f"  FAS 测试集 → {test_path}")

    # 简单统计
    print("\n" + "=" * 60)
    print("FAS 训练集年龄分布（幼年 + 成年）:")
    _print_age_stats(fas_train_df)
    print("\nFAS 测试集年龄分布（中间时期 5~12 岁）:")
    _print_age_stats(fas_test_df)
    print("=" * 60)


def _print_age_stats(df: pd.DataFrame) -> None:
    """重新计算年龄并打印分布统计。"""
    tmp = df.copy()
    tmp['dob'] = pd.to_datetime(tmp['dob'])
    tmp['Shootdate'] = pd.to_datetime(tmp['Shootdate'])
    tmp['age'] = (tmp['Shootdate'] - tmp['dob']).dt.days / 365.25
    ages = tmp['age']
    print(f"  样本数: {len(ages)}，个体数: {df['Id'].nunique()}")
    print(f"  年龄范围: {ages.min():.1f} ~ {ages.max():.1f} 岁")
    print(f"  均值: {ages.mean():.1f} 岁，中位数: {ages.median():.1f} 岁")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='构建 FAS 专用训练集和测试集')
    parser.add_argument('--input-csv',  type=str, default='dataset/train_new.csv',
                        help='输入 CSV（AIFR 训练集，包含 Id/Photo_Name/dob/Shootdate 等字段）')
    parser.add_argument('--output-dir', type=str, default='dataset',
                        help='输出目录（默认: dataset/）')
    parser.add_argument('--young-max',  type=float, default=5.0,
                        help='幼年上界（含），默认 5 岁')
    parser.add_argument('--old-min',    type=float, default=12.0,
                        help='成年下界（含），默认 12 岁')
    parser.add_argument('--threshold',  type=float, default=0.80,
                        help='幼年+成年占比阈值，达到则纳入 FAS 训练个体，默认 0.80')
    args = parser.parse_args()

    print("=" * 60)
    print("构建 FAS 专用数据集")
    print("=" * 60)
    build_fas_splits(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        young_max=args.young_max,
        old_min=args.old_min,
        threshold=args.threshold,
    )

