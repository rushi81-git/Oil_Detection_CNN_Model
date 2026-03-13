# ============================================================
#  model.py  –  Deep Feature-Aware Waste Detection CNN
# ============================================================
#
#  Architecture: WasteNet  (set BACKBONE = "wastenet" in config)
#
#  The model studies FOUR visual properties per image:
#
#  ┌─────────────────────────────────────────────────────┐
#  │               Input Image (3×224×224)               │
#  └──────┬───────────┬────────────┬────────────┬────────┘
#         │           │            │            │
#  ┌──────▼──────┐ ┌──▼──────┐ ┌──▼──────┐ ┌──▼──────┐
#  │   COLOUR    │ │ TEXTURE │ │  SHAPE  │ │BACKBONE │
#  │  HSV stats  │ │  Gabor  │ │  Edge   │ │ResNet-50│
#  │  + colour   │ │  LBP    │ │  map    │ │ deep    │
#  │  histogram  │ │  branch │ │  branch │ │ feats   │
#  └──────┬──────┘ └──┬──────┘ └──┬──────┘ └──┬──────┘
#         └───────────┴────────────┴────────────┘
#                              │
#                  ┌───────────▼──────────┐
#                  │  Channel + Spatial   │
#                  │  Attention (CBAM)    │
#                  └───────────┬──────────┘
#                              │
#                  ┌───────────▼──────────┐
#                  │   Fusion MLP head    │
#                  │   → num_classes      │
#                  └──────────────────────┘
#
#  Backbone options (set in config.py):
#    "wastenet"        – full multi-branch feature-aware model
#    "resnet50"        – standard ResNet-50 (baseline)
#    "efficientnet_b0" – EfficientNet baseline
#    "custom"          – lightweight scratch CNN
# ============================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

import config


# ═══════════════════════════════════════════════════════════════
# BUILDING BLOCKS
# ═══════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────
# Squeeze-and-Excitation  (channel attention)
# "Which feature channels are important?"
# ─────────────────────────────────────────────────────────────
class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(4, channels // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.se(x).view(x.size(0), x.size(1), 1, 1)
        return x * w


# ─────────────────────────────────────────────────────────────
# CBAM  (Channel + Spatial attention)
# "Which channels AND which spatial locations matter?"
# ─────────────────────────────────────────────────────────────
class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        # Channel attention
        mid = max(4, channels // reduction)
        self.ch_avg = nn.AdaptiveAvgPool2d(1)
        self.ch_max = nn.AdaptiveMaxPool2d(1)
        self.ch_mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )
        # Spatial attention
        self.sp_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sp_bn   = nn.BatchNorm2d(1)

    def forward(self, x):
        # Channel attention
        ca = torch.sigmoid(
            self.ch_mlp(self.ch_avg(x)) + self.ch_mlp(self.ch_max(x))
        ).view(x.size(0), x.size(1), 1, 1)
        x = x * ca
        # Spatial attention
        sa = torch.sigmoid(self.sp_bn(self.sp_conv(
            torch.cat([x.mean(1, keepdim=True),
                       x.max(1, keepdim=True)[0]], dim=1)
        )))
        return x * sa


# ─────────────────────────────────────────────────────────────
# Residual ConvBlock
# ─────────────────────────────────────────────────────────────
class ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int,
                 stride: int = 1, use_se: bool = True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride,
                      padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        self.skip = (nn.Sequential(
                         nn.Conv2d(in_ch, out_ch, 1, stride=stride,
                                   bias=False),
                         nn.BatchNorm2d(out_ch))
                     if in_ch != out_ch or stride != 1
                     else nn.Identity())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.se(self.conv(x)) + self.skip(x))


# ═══════════════════════════════════════════════════════════════
# FEATURE BRANCHES
# ═══════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────
# 1.  COLOUR BRANCH
#     Learns HSV-like colour distributions and chromatic
#     patterns that distinguish oil sheens, plastic colours,
#     and clean water.
# ─────────────────────────────────────────────────────────────
class ColourBranch(nn.Module):
    """
    Studies: hue, saturation, brightness, colour histograms.
    Uses wide kernels to capture large colour regions.
    """
    def __init__(self, out_dim: int = 256):
        super().__init__()
        # 1×1 conv learns colour relationships between channels
        self.colour_proj = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # Large receptive field to capture colour blobs / gradients
        self.large_rf = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),             # 112
            nn.Conv2d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),             # 56
        )
        self.detail = nn.Sequential(
            nn.Conv2d(32 + 64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            SEBlock(128),
            nn.AdaptiveAvgPool2d(4),     # 4×4
            nn.Flatten(),                # 128*16 = 2048
            nn.Linear(128 * 16, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        c1 = self.colour_proj(x)
        c2 = self.large_rf(x)
        # Upsample c1 to match c2's spatial size
        c1 = F.interpolate(c1, size=c2.shape[2:], mode="bilinear",
                           align_corners=False)
        return self.detail(torch.cat([c1, c2], dim=1))


# ─────────────────────────────────────────────────────────────
# 2.  TEXTURE BRANCH
#     Learns surface patterns: smooth oil sheens vs rough
#     plastic textures vs rippled water.
#     Uses multi-scale kernels like Gabor filters.
# ─────────────────────────────────────────────────────────────
class TextureBranch(nn.Module):
    """
    Studies: surface roughness, repetitive patterns, gradients.
    Multi-scale parallel convolutions simulate Gabor responses.
    """
    def __init__(self, out_dim: int = 256):
        super().__init__()
        # Parallel branches at different scales (like Gabor banks)
        self.scale1 = nn.Sequential(       # fine texture (3×3)
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        self.scale2 = nn.Sequential(       # medium texture (5×5)
            nn.Conv2d(3, 32, 5, padding=2, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        self.scale3 = nn.Sequential(       # coarse texture (7×7 dilated)
            nn.Conv2d(3, 32, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        # Gradient-like (horizontal + vertical Sobel approximation)
        self.grad = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=(1, 5), padding=(0, 2), bias=False),
            nn.Conv2d(16, 16, kernel_size=(5, 1), padding=(2, 0), bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
        )
        # Fuse
        self.fuse = nn.Sequential(
            nn.Conv2d(32 + 32 + 32 + 16, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            ResConvBlock(128, 128),
            SEBlock(128),
            nn.MaxPool2d(2),
            ResConvBlock(128, 128),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(128 * 16, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        s1 = self.scale1(x)
        s2 = self.scale2(x)
        s3 = self.scale3(x)
        g  = self.grad(x)
        return self.fuse(torch.cat([s1, s2, s3, g], dim=1))


# ─────────────────────────────────────────────────────────────
# 3.  SHAPE BRANCH
#     Learns object contours and structural forms:
#     bottle silhouettes, bag shapes, oil blob boundaries.
#     Uses edge-sensitive filters.
# ─────────────────────────────────────────────────────────────
class ShapeBranch(nn.Module):
    """
    Studies: edges, contours, boundaries, geometric forms.
    Extracts edge maps explicitly before deep encoding.
    """
    def __init__(self, out_dim: int = 256):
        super().__init__()
        # Learned edge detector (initialised Sobel-like)
        self.edge_detect = nn.Conv2d(3, 8, kernel_size=3,
                                     padding=1, bias=False)
        self._init_edge_weights()

        # Deep shape encoder
        self.encoder = nn.Sequential(
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8,  32,  3, padding=1, bias=False),
            nn.BatchNorm2d(32),  nn.ReLU(inplace=True),
            nn.MaxPool2d(2),              # 112
            ResConvBlock(32,  64),
            nn.MaxPool2d(2),              # 56
            ResConvBlock(64,  128),
            nn.MaxPool2d(2),              # 28
            ResConvBlock(128, 128),
            SEBlock(128),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(128 * 16, out_dim),
            nn.ReLU(inplace=True),
        )

    def _init_edge_weights(self):
        """Initialise with Sobel-like kernels to jump-start edge learning."""
        with torch.no_grad():
            sobel_x = torch.tensor(
                [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                dtype=torch.float32).view(1, 1, 3, 3)
            sobel_y = sobel_x.transpose(-1, -2)
            laplacian = torch.tensor(
                [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                dtype=torch.float32).view(1, 1, 3, 3)
            # Fill 8 filters: 3 RGB × Sobel_x + 3 × Sobel_y + 2 × Laplacian
            w = self.edge_detect.weight  # (8, 3, 3, 3)
            for ch in range(3):
                w[ch,     ch].copy_(sobel_x[0, 0])
                w[ch + 3, ch].copy_(sobel_y[0, 0])
            for i in range(2):
                ch = i % 3
                w[6 + i, ch].copy_(laplacian[0, 0])

    def forward(self, x):
        edges = self.edge_detect(x)
        return self.encoder(edges)


# ─────────────────────────────────────────────────────────────
# 4.  APPEARANCE / DEEP BACKBONE BRANCH
#     ResNet-50 pretrained on ImageNet captures high-level
#     semantic appearance: "does this look like waste?".
# ─────────────────────────────────────────────────────────────
class AppearanceBranch(nn.Module):
    """
    Studies: high-level semantic appearance, object identity,
    scene context.  Uses pretrained ResNet-50 features.
    """
    def __init__(self, out_dim: int = 512,
                 pretrained: bool = config.PRETRAINED):
        super().__init__()
        weights   = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone  = models.resnet50(weights=weights)

        # Unfreeze layer3 + layer4 for waste-specific fine-tuning
        for p in backbone.parameters():
            p.requires_grad = False
        for p in backbone.layer3.parameters():
            p.requires_grad = True
        for p in backbone.layer4.parameters():
            p.requires_grad = True

        # Keep everything up to (and including) avgpool
        self.stem    = nn.Sequential(backbone.conv1, backbone.bn1,
                                     backbone.relu, backbone.maxpool)
        self.layer1  = backbone.layer1
        self.layer2  = backbone.layer2
        self.layer3  = backbone.layer3
        self.layer4  = backbone.layer4
        self.avgpool = backbone.avgpool   # → (B, 2048, 1, 1)
        self.cbam    = CBAM(2048)

        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.cbam(x)
        x = self.avgpool(x)
        return self.proj(x)


# ═══════════════════════════════════════════════════════════════
# WASTENET  –  Full multi-branch model
# ═══════════════════════════════════════════════════════════════
class WasteNet(nn.Module):
    """
    Multi-branch feature-aware waste detection model.

    Each branch specialises in a different visual property:
      • ColourBranch    → hue, saturation, colour blobs
      • TextureBranch   → surface patterns, roughness
      • ShapeBranch     → edges, contours, object silhouettes
      • AppearanceBranch → deep semantic features (ResNet-50)

    All branch outputs are concatenated then fused through a
    gated attention MLP that learns which properties matter
    most for each class.
    """
    BRANCH_DIMS = {
        "colour"    : 256,
        "texture"   : 256,
        "shape"     : 256,
        "appearance": 512,
    }

    def __init__(self, num_classes: int,
                 pretrained: bool  = config.PRETRAINED,
                 dropout:    float = config.DROPOUT):
        super().__init__()

        self.colour     = ColourBranch(self.BRANCH_DIMS["colour"])
        self.texture    = TextureBranch(self.BRANCH_DIMS["texture"])
        self.shape      = ShapeBranch(self.BRANCH_DIMS["shape"])
        self.appearance = AppearanceBranch(self.BRANCH_DIMS["appearance"],
                                           pretrained)

        fused_dim = sum(self.BRANCH_DIMS.values())   # 256+256+256+512 = 1280

        # Gated feature fusion
        # Each branch gets a learned attention gate
        self.branch_gate = nn.Sequential(
            nn.Linear(fused_dim, 4),    # one gate per branch
            nn.Softmax(dim=1),
        )

        # Final classification head
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        # Extract all four feature types in parallel
        f_colour  = self.colour(x)       # (B, 256)
        f_texture = self.texture(x)      # (B, 256)
        f_shape   = self.shape(x)        # (B, 256)
        f_appear  = self.appearance(x)   # (B, 512)

        # Concatenate
        fused = torch.cat([f_colour, f_texture, f_shape, f_appear], dim=1)

        # Gated attention: scale each branch by its gate weight
        gates    = self.branch_gate(fused)        # (B, 4)
        d        = self.BRANCH_DIMS
        chunks   = [f_colour, f_texture, f_shape, f_appear]
        weighted = torch.cat([
            chunks[i] * gates[:, i:i+1]
            for i in range(4)
        ], dim=1)

        return self.classifier(fused + weighted)

    def get_branch_weights(self, x: torch.Tensor) -> dict:
        """
        Returns gate weights for each branch (useful for visualising
        which feature the model relied on most).
        """
        with torch.no_grad():
            f = torch.cat([
                self.colour(x),
                self.texture(x),
                self.shape(x),
                self.appearance(x),
            ], dim=1)
            gates = self.branch_gate(f).mean(0)
        return {
            "colour"    : gates[0].item(),
            "texture"   : gates[1].item(),
            "shape"     : gates[2].item(),
            "appearance": gates[3].item(),
        }


# ═══════════════════════════════════════════════════════════════
# BASELINE MODELS  (kept for comparison)
# ═══════════════════════════════════════════════════════════════
class ResNetWaste(nn.Module):
    def __init__(self, num_classes, pretrained=config.PRETRAINED,
                 dropout=config.DROPOUT):
        super().__init__()
        weights  = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)
        for p in backbone.parameters():
            p.requires_grad = False
        for layer in [backbone.layer3, backbone.layer4]:
            for p in layer.parameters():
                p.requires_grad = True
        in_f = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_f, 512), nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes),
        )
        self.model = backbone

    def forward(self, x):
        return self.model(x)


class EfficientNetWaste(nn.Module):
    def __init__(self, num_classes, pretrained=config.PRETRAINED,
                 dropout=config.DROPOUT):
        super().__init__()
        weights  = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        for p in backbone.features.parameters():
            p.requires_grad = False
        for p in backbone.features[-2:].parameters():
            p.requires_grad = True
        in_f = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_f, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )
        self.model = backbone

    def forward(self, x):
        return self.model(x)


class _ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x): return self.block(x)


class CustomCNN(nn.Module):
    def __init__(self, num_classes, dropout=config.DROPOUT):
        super().__init__()
        self.features = nn.Sequential(
            _ConvBlock(3, 32), _ConvBlock(32, 64),
            _ConvBlock(64, 128), _ConvBlock(128, 256), _ConvBlock(256, 512),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 512), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


# ═══════════════════════════════════════════════════════════════
# FACTORY
# ═══════════════════════════════════════════════════════════════
def build_model(num_classes: int,
                backbone:    str   = config.BACKBONE,
                pretrained:  bool  = config.PRETRAINED,
                dropout:     float = config.DROPOUT) -> nn.Module:
    """
    backbone options:
      "wastenet"        – full multi-branch feature-aware model (recommended)
      "resnet50"        – ResNet-50 baseline
      "efficientnet_b0" – EfficientNet-B0 baseline
      "custom"          – scratch CNN
    """
    b = backbone.lower()
    if b == "wastenet":
        model     = WasteNet(num_classes, pretrained, dropout)
        trainable = sum(p.numel() for p in model.parameters()
                        if p.requires_grad)
        total     = _count(model)
        print(f"[model] WasteNet (multi-branch feature-aware)")
        print(f"        Branches: colour | texture | shape | appearance")
        print(f"        Total params: {total:,}  |  Trainable: {trainable:,}")

    elif b == "resnet50":
        model = ResNetWaste(num_classes, pretrained, dropout)
        _print_params("ResNet-50", model)

    elif b in ("efficientnet_b0", "efficientnet"):
        model = EfficientNetWaste(num_classes, pretrained, dropout)
        _print_params("EfficientNet-B0", model)

    elif b == "custom":
        model = CustomCNN(num_classes, dropout)
        _print_params("CustomCNN", model)

    else:
        raise ValueError(f"Unknown backbone '{backbone}'. "
                         "Choose: wastenet | resnet50 | efficientnet_b0 | custom")

    return model


def _count(m): return sum(p.numel() for p in m.parameters())
def _print_params(name, model):
    t = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] {name} | trainable: {t:,} / {_count(model):,}")


# ═══════════════════════════════════════════════════════════════
# SMOKE TEST
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    x = torch.randn(2, 3, 224, 224)
    for bb in ("wastenet", "resnet50", "efficientnet_b0", "custom"):
        m = build_model(num_classes=6, backbone=bb)
        y = m(x)
        print(f"  {bb:20s}  output: {y.shape}")
        if bb == "wastenet":
            gates = m.get_branch_weights(x)
            print(f"  Branch attention gates: {gates}\n")
