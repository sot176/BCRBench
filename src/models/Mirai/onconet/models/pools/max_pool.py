"""Global max pooling head for the MIRAI onconet models."""

import torch
import torch.nn as nn
from .abstract_pool import AbstractPool
from .factory import RegisterPool

@RegisterPool('GlobalMaxPool')
class GlobalMaxPool(AbstractPool):

    """Global max pooling head."""
    def replaces_fc(self):
        return False

    def forward(self, x):
        spatially_flat_size = (*x.size()[:2], -1)
        x = x.view(spatially_flat_size)
        x, _ = torch.max(x, dim=-1)
        return None, x
