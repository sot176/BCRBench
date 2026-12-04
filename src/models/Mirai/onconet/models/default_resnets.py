# Implements a variety of resnet models

"""Predefined ResNet-18/34 wrappers for the MIRAI onconet backbone."""

from collections import OrderedDict
import torch.nn as nn
import torch.utils.model_zoo as model_zoo
from .blocks.basic_block import BasicBlock
from .factory import RegisterModel, load_pretrained_weights, get_layers
from .resnet_base import ResNet

model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
}

def load_pretrained_model(name):
    state_dict = model_zoo.load_url(model_urls[name])
    new_state_dict = OrderedDict()
    for key in state_dict.keys():
        if not 'layer' in key and not 'fc' in key:
            '''
                New name conventions places original downsampling layers
                under a downsampler module. So rename layer to downsampler.layer
            '''

            new_key = 'downsampler.{}'.format(key)
        elif 'layer' in key:
            '''
                New name conventions makes block layers under flatnamespace.
                Change layer1.block2.weight_blah to layer1_block2.weight_blah
            '''
            k_list = key.split('.')
            new_key = '{}_{}'.format(k_list[0], '.'.join(k_list[1:]))
        else:
            new_key = key
        new_state_dict[new_key] = state_dict[key]
    return new_state_dict


@RegisterModel("resnet18")
class Default_Resnet18(nn.Module):
    """ResNet-18 variant preconfigured for the MIRAI onconet backbone."""
    def __init__(self, args):
        super(Default_Resnet18, self).__init__()
        block_layout = [[('BasicBlock', 2)],
                        [('BasicBlock', 2)],
                        [('BasicBlock', 2)],
                        [('BasicBlock', 2)]]
        layers = get_layers(block_layout)
        self._model = ResNet(layers, args)
        if args.pretrained_on_imagenet:
            load_pretrained_weights(self._model,
                                    load_pretrained_model('resnet18'))

    def forward(self, x, risk_factors=None, batch=None):
        return self._model(x, risk_factors=risk_factors, batch=batch)

    def cuda(self, device=None):
        self._model = self._model.cuda(device)
        return self


@RegisterModel("resnet34")
class Default_Resnet34(nn.Module):
    """ResNet-34 variant preconfigured for the MIRAI onconet backbone."""
    def __init__(self, args):
        super(Default_Resnet34, self).__init__()
        block_layout = [[('BasicBlock', 3)],
                        [('BasicBlock', 4)],
                        [('BasicBlock', 6)],
                        [('BasicBlock', 3)]]
        layers = get_layers(block_layout)
        self._model = ResNet(layers, args)
        if args.pretrained_on_imagenet:
            load_pretrained_weights(self._model,
                                    load_pretrained_model('resnet34'))

    def forward(self, x, risk_factors=None, batch=None):
        return self._model(x, risk_factors=risk_factors, batch=batch)

    def cuda(self, device=None):
        self._model = self._model.cuda(device)
        return self
