"""
models/fr_primate_lite.py

Face-Recognition-only wrapper for inference / feature extraction.
Wraps AIResNetPrimateLite and exposes a simple encode() method.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.aifr_primate_lite import AIResNetPrimateLite


class FRPrimateLite(nn.Module):
    """
    Thin wrapper that returns only the L2-normalised embedding vector.
    Used during inference / gallery building.
    """

    def __init__(self, input_size: int = 112, age_group: int = 5, use_csa: bool = True):
        super().__init__()
        self.backbone = AIResNetPrimateLite(
            input_size=input_size,
            age_group=age_group,
            use_csa=use_csa,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalised 512-d embedding."""
        embedding, *_ = self.backbone(x)
        return F.normalize(embedding, p=2, dim=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for forward()."""
        return self(x)

    def load_backbone_weights(self, path: str, strict: bool = False):
        """Load weights from a checkpoint (handles DDP module. prefix)."""
        from common.ops import load_network
        state = load_network(path)
        # strip 'backbone.' prefix if saved that way
        from collections import OrderedDict
        new_state = OrderedDict()
        for k, v in state.items():
            if k.startswith('backbone.'):
                new_state[k[len('backbone.'):]] = v
            else:
                new_state[k] = v
        self.backbone.load_state_dict(new_state, strict=strict)






