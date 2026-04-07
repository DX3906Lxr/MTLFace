#!/usr/bin/env python
"""
train_mtlface_primate_lite.py

MTLFace-Primate-Lite 训练入口（由 torchrun 调用）。
支持两阶段训练:
  阶段一 (AIFR only):  --train_fr
  阶段二 (AIFR+FAS):   --train_fr --train_fas

用法请参见 training/train_aifr.sh 和 training/train_joint.sh
"""
import os
import os.path as osp
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

from primate_lite import MTLFacePrimateLite


if __name__ == '__main__':
    parser = MTLFacePrimateLite.parser()
    args = parser.parse_args()

    dist.init_process_group(backend='nccl', init_method='env://')
    local_rank = int(os.environ.get('LOCAL_RANK', args.local_rank))
    args.local_rank = local_rank
    torch.cuda.set_device(local_rank)

    if local_rank == 0:
        print(args)

    model = MTLFacePrimateLite(args)
    model.fit()

