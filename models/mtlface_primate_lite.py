"""
models/mtlface_primate_lite.py

Top-level model container for the MTLFace Primate Lite system.
Holds backbone + generator + discriminator and exposes forward passes
for both the AIFR stage and the joint AIFR+FAS stage.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.aifr_primate_lite import AIResNetPrimateLite
from common.networks import AgingModule, PatchDiscriminator


class MTLFacePrimateLite(nn.Module):
    """
    Full MTLFace Primate Lite model.

    Stages
    ------
    Stage 1 (AIFR only)  : forward_fr()
    Stage 2 (AIFR + FAS) : forward_fr() + forward_gen() + forward_disc()
    Inference            : encode()
    """

    def __init__(
        self,
        input_size: int = 112,
        age_group: int = 5,
        use_csa: bool = True,
        gen_repeat: int = 4,
    ):
        super().__init__()
        self.age_group  = age_group
        self.input_size = input_size

        self.backbone      = AIResNetPrimateLite(input_size, age_group, use_csa)
        self.generator     = AgingModule(age_group=age_group, repeat_num=gen_repeat)
        self.discriminator = PatchDiscriminator(age_group=age_group)

    # ── Stage 1 & 2: face recognition forward ───────────────────
    def forward_fr(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns: embedding, x_id, x_age, age_pred, group_pred
        """
        return self.backbone(x)

    # ── Stage 2: generator forward ──────────────────────────────
    def forward_gen(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate synthesised face at target age-group `condition`.

        Parameters
        ----------
        x         : (B, 3, H, W) input image tensor
        condition : (B,) integer age-group indices

        Returns
        -------
        fake_img : (B, 3, H, W)
        """
        x_1, x_2, x_3, x_4, x_5, x_id, x_age, embedding, age_pred, group_pred = \
            self.backbone(x, return_shortcuts=True)
        fake_img = self.generator(
            x, x_1, x_2, x_3, x_4, x_5, x_id, x_age, condition
        )
        return fake_img

    # ── Stage 2: discriminator forward ──────────────────────────
    def forward_disc(
        self,
        img: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        return self.discriminator(img, condition)

    # ── Inference: L2-normalised embedding ──────────────────────
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalised 512-d face embedding."""
        embedding, *_ = self.backbone(x)
        return F.normalize(embedding, p=2, dim=1)

    # ── Synthesise at multiple age groups ───────────────────────
    @torch.no_grad()
    def synthesise_ages(
        self,
        x: torch.Tensor,
        target_groups: list[int],
    ) -> dict[int, torch.Tensor]:
        """
        Synthesise the face at each target age group index.

        Parameters
        ----------
        x             : (1, 3, H, W) or (B, 3, H, W)
        target_groups : list of age-group indices

        Returns
        -------
        {group_idx: synthesised_image_tensor}
        """
        x_1, x_2, x_3, x_4, x_5, x_id, x_age, embedding, age_pred, group_pred = \
            self.backbone(x, return_shortcuts=True)
        out = {}
        for g in target_groups:
            cond = torch.full((x.size(0),), g, dtype=torch.long, device=x.device)
            out[g] = self.generator(x, x_1, x_2, x_3, x_4, x_5, x_id, x_age, cond)
        return out
