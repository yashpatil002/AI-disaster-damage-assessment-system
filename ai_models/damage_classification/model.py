"""Damage classification network.

A ResNet-18 (ImageNet pretrained) fine-tuned to predict the damage class of a
building crop.

The deployed model uses **three** classes:

    0 - no-damage
    1 - moderate-damage
    2 - destroyed

The xBD dataset itself distinguishes four damage states.  ``minor-damage`` and
``major-damage`` are merged into ``moderate-damage`` because they are confused
with one another far more often than with any other class, and because the
merge roughly doubles the amount of training data available for the combined
class.  The original xBD subtypes are preserved verbatim in the dataset
(``data/annotations/building_crops/<xbd-subtype>/``); the merge only happens in
the derived ``building_crops_3class`` folder used for training.

When the ImageNet weights are unavailable (offline environment) the network
falls back to random initialisation, which is documented in
MODEL_DOCUMENTATION.md.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

DAMAGE_CLASSES = ["no-damage", "moderate-damage", "destroyed"]
NUM_DAMAGE_CLASSES = len(DAMAGE_CLASSES)

# The xBD subtype -> deployed class mapping (used by the dataset preparation
# script and documented in DATASET_DOCUMENTATION.md).
XBD_SUBTYPE_MERGE = {
    "no-damage": "no-damage",
    "minor-damage": "moderate-damage",
    "major-damage": "moderate-damage",
    "destroyed": "destroyed",
}


class DamageClassifier(nn.Module):
    def __init__(self, num_classes: int = NUM_DAMAGE_CLASSES, pretrained: bool = True,
                 dropout: float = 0.3):
        super().__init__()
        weights = None
        if pretrained:
            try:
                weights = models.ResNet18_Weights.IMAGENET1K_V1
            except Exception:  # pragma: no cover
                weights = None
        try:
            backbone = models.resnet18(weights=weights)
        except Exception:  # pragma: no cover - offline fallback
            backbone = models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


def build_model(pretrained: bool = True, num_classes: int = NUM_DAMAGE_CLASSES
                ) -> DamageClassifier:
    return DamageClassifier(num_classes=num_classes, pretrained=pretrained)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
