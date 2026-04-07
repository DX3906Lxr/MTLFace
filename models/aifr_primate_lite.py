"""
models/aifr_primate_lite.py

AIResNetPrimateLite: IResNet-50 backbone + FSM (AttentionModule) + AgeEstimationModule.
This is the primate-face variant of the Age-Invariant Face Recognition backbone.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from backbone.irse import IResNet
from backbone.aifr import AttentionModule, AgeEstimationModule


class CSA(nn.Module):
    """Channel-Spatial Attention — lightweight refinement block."""

    def __init__(self, channels: int = 512):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // 16, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 16, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        w = self.avg_pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class AIResNetPrimateLite(nn.Module):
    """
    Backbone for primate face recognition.
    Wraps IResNet-50 with FSM + optional CSA + AgeEstimationModule.

    Outputs
    -------
    embedding : (B, 512)  L2-normalised face embedding
    x_id      : (B, 512, H, W)  age-invariant feature map
    x_age     : (B, 512, H, W)  age-related feature map
    age_pred  : (B, 101)  DEX age distribution
    group_pred: (B, age_group)  soft age-group logits
    """

    def __init__(self, input_size: int = 112, age_group: int = 5, use_csa: bool = True):
        super().__init__()
        self.input_size = input_size
        self.age_group = age_group

        # ── backbone layers (same as IResNet-50) ────────────────
        from backbone.irse import bottleneck_IR, get_block
        from torch.nn import Sequential, Conv2d, BatchNorm2d, PReLU, Dropout, Flatten, Linear, BatchNorm1d

        self.input_layer = Sequential(
            Conv2d(3, 64, (3, 3), 1, 1, bias=False),
            BatchNorm2d(64),
            PReLU(64),
        )
        self.block1 = get_block(bottleneck_IR, in_channel=64,  depth=64,  num_units=3)
        self.block2 = get_block(bottleneck_IR, in_channel=64,  depth=128, num_units=4)
        self.block3 = get_block(bottleneck_IR, in_channel=128, depth=256, num_units=14)
        self.block4 = get_block(bottleneck_IR, in_channel=256, depth=512, num_units=3)

        # ── FSM (feature separation module) ─────────────────────
        self.fsm = AttentionModule(channels=512)

        # ── optional CSA on identity branch ─────────────────────
        self.use_csa = use_csa
        if use_csa:
            self.csa = CSA(channels=512)

        # ── identity embedding head ──────────────────────────────
        spatial = input_size // 16          # 7 for 112-px input
        self.output_layer = Sequential(
            BatchNorm2d(512),
            Dropout(),
            Flatten(),
            Linear(512 * spatial * spatial, 512),
            BatchNorm1d(512),
        )

        # ── age estimation head ──────────────────────────────────
        self.age_estimator = AgeEstimationModule(input_size=input_size, age_group=age_group)

        self._initialize_weights()

    # ── forward ─────────────────────────────────────────────────
    def forward(
        self,
        x: torch.Tensor,
        return_shortcuts: bool = False,
    ):
        x_1 = self.input_layer(x)   # (B, 64,  112, 112)
        x_2 = self.block1(x_1)      # (B, 64,   56,  56)
        x_3 = self.block2(x_2)      # (B, 128,  28,  28)
        x_4 = self.block3(x_3)      # (B, 256,  14,  14)
        x_5 = self.block4(x_4)      # (B, 512,   7,   7)

        x_id, x_age = self.fsm(x_5)

        if self.use_csa:
            x_id = self.csa(x_id)

        embedding = self.output_layer(x_id)
        age_pred, group_pred = self.age_estimator(x_age)

        if return_shortcuts:
            return x_1, x_2, x_3, x_4, x_5, x_id, x_age, embedding, age_pred, group_pred

        return embedding, x_id, x_age, age_pred, group_pred

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.zero_()






