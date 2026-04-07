"""
自定义数据集加载器，用于7467318数据集
适配MTLFace官方训练代码
"""
import torch
import torch.utils.data as tordata
import os.path as osp
import os
import re
import unicodedata
import numpy as np
from torchvision.datasets.folder import pil_loader
import pandas as pd
import random
from datetime import datetime

from common.ops import age2group


# ── 各数据集图像根目录配置 ──────────────────────────────────────
# 优先从环境变量读取，方便云端/本地切换
# 云端使用示例:
#   export AGEDB_DIR=/workspace/MTLFace/人脸数据集/82bd6-main/AgeDB
#   export FGNET_DIR=/workspace/MTLFace/人脸数据集/FGNET/images
#   export CACD_DIR=/workspace/MTLFace/人脸数据集/CACD/images/CACD2000
_BASE = os.path.dirname(os.path.abspath(__file__))
AGEDB_DIR = os.environ.get('AGEDB_DIR',
    osp.join(_BASE, '人脸数据集/82bd6-main/AgeDB'))
FGNET_DIR = os.environ.get('FGNET_DIR',
    osp.join(_BASE, '人脸数据集/FGNET/images'))
CACD_DIR  = os.environ.get('CACD_DIR',
    osp.join(_BASE, '人脸数据集/CACD/images/CACD2000'))


def _classify_dataset(photo_name):
    """根据文件名判断图像来自哪个数据集"""
    stem = photo_name.rsplit('.', 1)[0]
    last = stem.split('_')[-1]
    if re.match(r'^\d{3}[Aa]', photo_name):    # FGNET: 001A02.JPG
        return 'FGNET'
    elif last in ('m', 'f'):                    # AgeDB: 268_Name_age_m.jpg
        return 'AgeDB'
    elif re.match(r'^\d{4,}$', last):          # CACD: 53_Name_0001.jpg
        return 'CACD'
    return 'MFD'                               # 原始 MFD 数据集


def _find_file(directory, filename):
    """
    在目录中查找文件，兼容 NFC/NFD Unicode 规范化差异。
    macOS 文件系统用 NFD，Linux 文件系统用 NFC。
    """
    path = osp.join(directory, filename)
    if osp.exists(path):
        return path
    path_nfc = osp.join(directory, unicodedata.normalize('NFC', filename))
    if osp.exists(path_nfc):
        return path_nfc
    path_nfd = osp.join(directory, unicodedata.normalize('NFD', filename))
    if osp.exists(path_nfd):
        return path_nfd
    return path  # 找不到时返回原路径，让 pil_loader 抛出原始错误


def _resolve_img_path(image_root, id_val, photo_name):
    """
    解析图像的真实路径：
    - AgeDB / FGNET / CACD：直接从各自数据集目录查找（不依赖软链接）
    - MFD 原始数据集：使用 image_root/Images/{id}/{photo_name} 软链接路径
    """
    ds = _classify_dataset(photo_name)
    if ds == 'AgeDB':
        return _find_file(AGEDB_DIR, photo_name)
    elif ds == 'FGNET':
        path = _find_file(FGNET_DIR, photo_name)
        if not osp.exists(path):
            path = _find_file(FGNET_DIR, photo_name.upper())
        return path
    elif ds == 'CACD':
        return _find_file(CACD_DIR, photo_name)
    else:
        # MFD 原始数据集：image_root/Images/{id}/{photo_name}
        id_dir = osp.join(image_root, 'Images', str(id_val))
        return _find_file(id_dir, photo_name)



class MFDTrainDataset(tordata.Dataset):
    """
    用于AIFR训练的数据集
    返回: img, label(id), age, gender
    支持 AgeDB / FGNET / CACD / MFD 混合数据集
    """
    def __init__(self, csv_path, image_root, transforms=None):
        self.transforms = transforms
        self.image_root = image_root

        df = pd.read_csv(csv_path)

        df['dob']       = pd.to_datetime(df['dob'])
        df['Shootdate'] = pd.to_datetime(df['Shootdate'])
        df['age']       = (df['Shootdate'] - df['dob']).dt.days / 365.25

        # 性别：m->1, f->0, unknown->-1（FGNET/CACD 无性别标注）
        df['gender'] = df['Sex'].map({'m': 1, 'f': 0, 'unknown': -1})
        df['gender'] = df['gender'].fillna(-1).astype(int)

        df = df[df['age'] >= 0].reset_index(drop=True)

        self.data        = df
        self.ids         = df['Id'].values.astype(int)
        self.classes     = np.unique(self.ids)
        self.ages        = df['age'].values.astype(np.float32)
        self.genders     = df['gender'].values.astype(int)
        self.photo_names = df['Photo_Name'].values

        self.id_to_label = {id_val: idx for idx, id_val in enumerate(self.classes)}
        self.labels      = np.array([self.id_to_label[v] for v in self.ids])

        print(f"数据集加载完成:")
        print(f"  总样本数: {len(self.data)}")
        print(f"  身份数量: {len(self.classes)}")
        print(f"  年龄范围: {self.ages.min():.1f} - {self.ages.max():.1f}")
        print(f"  男性样本: {(self.genders == 1).sum()}, "
              f"女性样本: {(self.genders == 0).sum()}, "
              f"未知性别: {(self.genders == -1).sum()}")
        print(f"  AGEDB_DIR: {AGEDB_DIR} (exists={osp.isdir(AGEDB_DIR)})")
        print(f"  FGNET_DIR: {FGNET_DIR} (exists={osp.isdir(FGNET_DIR)})")
        print(f"  CACD_DIR:  {CACD_DIR}  (exists={osp.isdir(CACD_DIR)})")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        id_val     = self.ids[index]
        photo_name = self.photo_names[index]
        img_path   = _resolve_img_path(self.image_root, id_val, photo_name)

        img = pil_loader(img_path)
        if self.transforms is not None:
            img = self.transforms(img)

        return img, self.labels[index], self.ages[index], self.genders[index]


class MFDAgingDataset(tordata.Dataset):
    """
    用于FAS训练的数据集
    返回: target_img, target_label(age_group)
    """
    def __init__(self, csv_path, image_root, age_group, total_pairs, transforms=None):
        self.transforms = transforms
        self.image_root = image_root
        self.age_group  = age_group

        df = pd.read_csv(csv_path)

        df['dob']       = pd.to_datetime(df['dob'])
        df['Shootdate'] = pd.to_datetime(df['Shootdate'])
        df['age']       = (df['Shootdate'] - df['dob']).dt.days / 365.25

        df['gender'] = df['Sex'].map({'m': 1, 'f': 0, 'unknown': -1})
        df['gender'] = df['gender'].fillna(-1).astype(int)

        df = df[df['age'] >= 0].reset_index(drop=True)

        self.data        = df
        self.ids         = df['Id'].values.astype(int)
        self.classes     = np.unique(self.ids)
        self.ages        = df['age'].values.astype(np.float32)
        self.genders     = df['gender'].values.astype(int)
        self.photo_names = df['Photo_Name'].values

        self.groups = age2group(self.ages, age_group=age_group).astype(int)

        self.label_group_images = []
        for i in range(age_group):
            group_indices = np.where(self.groups == i)[0]
            group_paths = []
            for idx in group_indices:
                path = _resolve_img_path(
                    image_root, self.ids[idx], self.photo_names[idx]
                )
                group_paths.append(path)
            self.label_group_images.append(group_paths)
            print(f"  年龄组 {i}: {len(group_paths)} 张图片")

        non_empty_groups = [
            i for i in range(age_group)
            if len(self.label_group_images[i]) > 0
        ]
        print(f"\n  非空年龄组: {non_empty_groups}")
        empty = [i for i in range(age_group) if len(self.label_group_images[i]) == 0]
        if empty:
            print(f"  警告: 年龄组 {empty} 为空")

        np.random.seed(0)
        if len(non_empty_groups) == 0:
            raise ValueError("所有年龄组都为空！无法进行FAS训练。")
        self.target_labels = np.random.choice(non_empty_groups, size=total_pairs)
        self.total_pairs   = total_pairs

        print(f"FAS数据集加载完成:")
        print(f"  总配对数: {total_pairs}")
        print(f"  年龄组数: {age_group}")

    def __getitem__(self, index):
        target_label = self.target_labels[index]

        if len(self.label_group_images[target_label]) == 0:
            non_empty = [i for i in range(self.age_group)
                         if len(self.label_group_images[i]) > 0]
            if not non_empty:
                raise ValueError("所有年龄组都为空！")
            target_label = random.choice(non_empty)

        raw_path  = random.choice(self.label_group_images[target_label])
        dir_part  = osp.dirname(raw_path)
        file_part = osp.basename(raw_path)
        img_path  = _find_file(dir_part, file_part)

        img = pil_loader(img_path)
        if self.transforms is not None:
            img = self.transforms(img)

        return img, target_label

    def __len__(self):
        return self.total_pairs
