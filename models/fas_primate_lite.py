"""
models/fas_primate_lite.py

Face Age Synthesis (FAS) module for MTLFace Primate Lite.
Consumes the intermediate feature maps from AIResNetPrimateLite
and generates a target-age face image via a U-Net-style decoder
with task-routing residual blocks.
"""
from __future__ import annotations

import torch
import torch.nn as nn

# Re-export AgingModule and PatchDiscriminator from the shared networks module
from common.networks import AgingModule, PatchDiscriminator

__all__ = ['AgingModule', 'PatchDiscriminator', 'FASPrimateLite']


class FASPrimateLite(nn.Module):
    """
    Convenience wrapper that groups the AgingModule generator and
    PatchDiscriminator into a single object for checkpoint I/O.
    """

    def __init__(self, age_group: int = 5, repeat_num: int = 4):
        super().__init__()
        self.generator    = AgingModule(age_group=age_group, repeat_num=repeat_num)
        self.discriminator = PatchDiscriminator(age_group=age_group)

    def generate(
        self,
        input_img: torch.Tensor,
        x_1: torch.Tensor,
        x_2: torch.Tensor,
        x_3: torch.Tensor,
        x_4: torch.Tensor,
        x_5: torch.Tensor,
        x_id: torch.Tensor,
        x_age: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """Generate a face conditioned on `condition` (target age-group index)."""
        return self.generator(input_img, x_1, x_2, x_3, x_4, x_5, x_id, x_age, condition)

    def discriminate(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.discriminator(x, condition)






