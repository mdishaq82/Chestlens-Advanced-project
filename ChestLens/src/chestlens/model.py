import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import DenseNet121_Weights, densenet121
from .common import LABELS


class ChestNet(nn.Module):
    """ImageNet DenseNet121. Only denseblock4, norm5 and the four-output head are fitted."""

    def __init__(self, pretrained=False):
        super().__init__()
        net = densenet121(weights=DenseNet121_Weights.DEFAULT if pretrained else None)
        layers = list(net.features.children())
        self.trunk = nn.Sequential(*layers[:-2])
        self.tail = nn.Sequential(*layers[-2:])
        self.head = nn.Linear(net.classifier.in_features, len(LABELS))
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        self.trunk.requires_grad_(False)

    def encode(self, gray):
        return self.trunk((gray - self.mean) / self.std)

    def activations(self, encoded):
        return F.relu(self.tail(encoded))

    def classify(self, activations):
        return self.head(activations.mean(dim=(2, 3)))

    def forward(self, gray):
        return self.classify(self.activations(self.encode(gray)))

    def scores_maps(self, gray):
        feats = self.activations(self.encode(gray))
        scores = self.classify(feats).sigmoid()
        # For global-average pooling + a linear head, d(logit)/d(A_kij)=w_k/(H*W).
        # ReLU and per-map normalization remove the common positive scale factor.
        maps = F.relu(F.conv2d(feats, self.head.weight[:, :, None, None]))
        lo = maps.amin(dim=(2, 3), keepdim=True)
        maps = (maps - lo) / (maps.amax(dim=(2, 3), keepdim=True) - lo).clamp_min(1e-8)
        return scores, maps


def gray_batch(arr):
    return torch.from_numpy(arr.copy()).float().unsqueeze(1).div_(255)
