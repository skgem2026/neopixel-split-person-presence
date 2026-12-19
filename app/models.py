"""Model definitions shared by the demo app.

These classes are identical to the ones defined in the notebook
(notebooks/neopixel_split_person_presence.ipynb, section 4 and 8.1), so the
weights saved by the notebook load here without changes.
"""
import copy

import torch
import torch.nn as nn

IMG_SIZE = 96


def conv_bn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU6(inplace=True))


def ds_block(cin, cout):
    """Depthwise-separable convolution: 3x3 depthwise + 1x1 pointwise."""
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU6(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU6(inplace=True))


class NeoPixelCNN(nn.Module):
    def __init__(self, num_classes=2, dropout=0.3):
        super().__init__()
        self.channels = (32, 64, 128, 256)
        self.stem = conv_bn(3, 16, stride=2)
        self.stages = nn.ModuleList([
            nn.Sequential(ds_block(16, 32), nn.MaxPool2d(2)),
            nn.Sequential(ds_block(32, 64), ds_block(64, 64), nn.MaxPool2d(2)),
            nn.Sequential(ds_block(64, 128), ds_block(128, 128), nn.MaxPool2d(2)),
            nn.Sequential(ds_block(128, 256), ds_block(256, 256)),
        ])
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(256, num_classes))

    def head(self, x, k):
        x = self.stem(x)
        for s in self.stages[:k]:
            x = s(x)
        return x

    def tail(self, x, k):
        for s in self.stages[k:]:
            x = s(x)
        return self.classifier(x)

    def forward(self, x):
        return self.tail(self.head(x, len(self.stages)), len(self.stages))


class Quantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bits):
        levels = 2 ** bits - 1
        return torch.round(x * levels) / levels

    @staticmethod
    def backward(ctx, g):
        return g, None


class SplitNeoPixel(nn.Module):
    def __init__(self, base, k, bits, bottleneck_ch=8):
        super().__init__()
        self.base, self.k, self.bits = copy.deepcopy(base), k, bits
        self.freeze_base = False
        c = base.channels[k - 1]
        with torch.no_grad():
            self.feat_hw = tuple(base.head(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE), k).shape[-2:])
        self.encoder = nn.Conv2d(c, bottleneck_ch, 1)
        self.decoder = nn.Sequential(nn.Conv2d(bottleneck_ch, c, 1, bias=False), nn.BatchNorm2d(c),
                                     nn.ReLU(inplace=True))

    def camera(self, x):
        z = torch.sigmoid(self.encoder(self.base.head(x, self.k)).float())
        return Quantize.apply(z, self.bits)

    def server(self, z):
        return self.base.tail(self.decoder(z), self.k)

    def forward(self, x):
        return self.server(self.camera(x))

    def payload_bytes(self):
        return self.encoder.out_channels * self.feat_hw[0] * self.feat_hw[1] * self.bits / 8
