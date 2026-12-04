"""Abstract pooling-head interface for the MIRAI onconet models."""

from abc import ABCMeta, abstractmethod
import torch.nn as nn


class AbstractPool(nn.Module):
    """Abstract pooling-head interface."""
    __metaclass__ = ABCMeta

    def __init__(self, args, num_chan):
        super(AbstractPool, self).__init__()

    @property
    @abstractmethod
    def replaces_fc(self):
        pass
