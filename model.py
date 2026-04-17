import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class Bearing1DCNN(nn.Module):
    """Baseline 1D CNN for bearing fault classification."""

    def __init__(self, num_classes: int = 5):
        super().__init__()

        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(p=0.5)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.conv3(x))
        x = self.global_avg_pool(x).squeeze(-1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


# --- ResNet-18 style 1D ---


class BasicBlock1D(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet1D(nn.Module):
    def __init__(self, num_classes: int = 5, layers: List[int] = None):
        super().__init__()
        if layers is None:
            layers = [2, 2, 2, 2]
        self.in_planes = 64

        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(BasicBlock1D, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(BasicBlock1D, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock1D, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(BasicBlock1D, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512 * BasicBlock1D.expansion, num_classes)

    def _make_layer(self, block, planes: int, num_blocks: int, stride: int) -> nn.Module:
        strides = [stride] + [1] * (num_blocks - 1)
        layers_list = []
        for s in strides:
            layers_list.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers_list)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).squeeze(-1)
        return self.fc(x)


# --- ResNeXt (grouped bottleneck) 1D ---


class ResNeXtBottleneck1D(nn.Module):
    expansion = 2

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        cardinality: int = 32,
        width_per_group: int = 4,
    ):
        super().__init__()
        width = cardinality * width_per_group
        self.conv1 = nn.Conv1d(in_planes, width, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(width)
        self.conv2 = nn.Conv1d(
            width,
            width,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=cardinality,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(width)
        self.conv3 = nn.Conv1d(width, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(planes * self.expansion)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_planes,
                    planes * self.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(planes * self.expansion),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNeXt1D(nn.Module):
    def __init__(self, num_classes: int = 5, layers: List[int] = None):
        super().__init__()
        if layers is None:
            layers = [3, 4, 6, 3]
        self.in_planes = 64

        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, layers[0], stride=1)
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512 * ResNeXtBottleneck1D.expansion, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Module:
        strides = [stride] + [1] * (num_blocks - 1)
        layers_list = []
        for s in strides:
            layers_list.append(ResNeXtBottleneck1D(self.in_planes, planes, s))
            self.in_planes = planes * ResNeXtBottleneck1D.expansion
        return nn.Sequential(*layers_list)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).squeeze(-1)
        return self.fc(x)


# --- MobileNet-style depthwise separable 1D ---


def _make_divisible(v: int, divisor: int = 8) -> int:
    return max(divisor, int(v + divisor / 2) // divisor * divisor)


class DepthwiseSeparable1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm1d(in_ch)
        self.pointwise = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.depthwise(x)))
        return F.relu(self.bn2(self.pointwise(x)))


class MobileNet1D(nn.Module):
    def __init__(self, num_classes: int = 5, width_mult: float = 1.0):
        super().__init__()
        ch = _make_divisible(32 * width_mult)
        self.stem = nn.Sequential(
            nn.Conv1d(1, ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(ch),
            nn.ReLU(inplace=True),
        )

        cfg = [
            # out_ch, stride, repeats
            (64, 1, 1),
            (128, 2, 2),
            (128, 1, 1),
            (256, 2, 2),
            (256, 1, 1),
            (512, 2, 2),
            (512, 1, 5),
            (1024, 2, 2),
            (1024, 1, 1),
        ]

        layers = []
        in_ch = ch
        for out, s, n in cfg:
            out = _make_divisible(out * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                layers.append(DepthwiseSeparable1D(in_ch, out, stride))
                in_ch = out

        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.avgpool(x).squeeze(-1)
        return self.fc(x)


# --- EfficientNet-style MBConv 1D ---


class SE1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(1, channels // reduction)
        self.fc1 = nn.Conv1d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv1d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1, keepdim=True)
        s = F.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s


class MBConv1D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int,
        expand_ratio: int,
        se_ratio: float = 0.25,
    ):
        super().__init__()
        hidden = in_ch * expand_ratio
        self.use_res = stride == 1 and in_ch == out_ch

        layers = []
        if expand_ratio != 1:
            layers += [
                nn.Conv1d(in_ch, hidden, kernel_size=1, bias=False),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
            ]
        else:
            hidden = in_ch

        layers += [
            nn.Conv1d(
                hidden,
                hidden,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=hidden,
                bias=False,
            ),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
        ]
        if se_ratio > 0:
            layers.append(SE1D(hidden, reduction=max(1, int(1 / se_ratio))))
        layers += [
            nn.Conv1d(hidden, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res:
            out = out + x
        return out


class EfficientNet1D(nn.Module):
    """Lightweight MBConv stack inspired by EfficientNet (1D signal version)."""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        ch = 32
        self.stem = nn.Sequential(
            nn.Conv1d(1, ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(ch),
            nn.ReLU(inplace=True),
        )

        # (expand, out_ch, repeats, stride, k)
        cfg = [
            (1, 16, 1, 1, 3),
            (6, 24, 2, 2, 3),
            (6, 40, 2, 2, 3),
            (6, 80, 3, 2, 3),
            (6, 112, 3, 1, 3),
            (6, 192, 4, 2, 3),
            (6, 320, 1, 1, 3),
        ]

        layers = []
        in_ch = ch
        for expand, out_ch, repeats, stride, k in cfg:
            for i in range(repeats):
                s = stride if i == 0 else 1
                layers.append(
                    MBConv1D(in_ch, out_ch, k, s, expand_ratio=expand, se_ratio=0.25)
                )
                in_ch = out_ch

        self.blocks = nn.Sequential(*layers)
        head_ch = max(128, in_ch)
        self.head_conv = nn.Sequential(
            nn.Conv1d(in_ch, head_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(head_ch),
            nn.ReLU(inplace=True),
        )
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(head_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head_conv(x)
        x = self.avgpool(x).squeeze(-1)
        return self.fc(x)


# --- Attention CNN 1D ---

class SpatialAttention1D(nn.Module):
    """Spatial attention module for 1D signals."""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1 = nn.Conv1d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        s = torch.cat([avg_out, max_out], dim=1)
        s = self.conv1(s)
        return x * self.sigmoid(s)


class CBAMBlock1D(nn.Module):
    """Convolutional Block Attention Module for 1D."""
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        # SE1D is already defined above and serves as channel attention
        self.channel_gate = SE1D(channels, reduction)
        self.spatial_gate = SpatialAttention1D()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_gate(x)
        x = self.spatial_gate(x)
        return x


class AttentionCNN1D(nn.Module):
    """CNN with Channel and Spatial Attention mechanisms."""
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.att1 = CBAMBlock1D(32)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.att2 = CBAMBlock1D(64)
        self.pool2 = nn.MaxPool1d(2)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(128)
        self.att3 = CBAMBlock1D(128)
        
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.att1(x)
        x = self.pool1(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.att2(x)
        x = self.pool2(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.att3(x)

        x = self.global_avg_pool(x).squeeze(-1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


class MobileNetAttention1D(nn.Module):
    """MobileNet 1D backbone with CBAM attention module."""
    def __init__(self, num_classes: int = 5, width_mult: float = 1.0):
        super().__init__()
        ch = _make_divisible(32 * width_mult)
        self.stem = nn.Sequential(
            nn.Conv1d(1, ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(ch),
            nn.ReLU(inplace=True),
        )

        cfg = [
            # out_ch, stride, repeats
            (64, 1, 1),
            (128, 2, 2),
            (128, 1, 1),
            (256, 2, 2),
            (256, 1, 1),
            (512, 2, 2),
            (512, 1, 5),
            (1024, 2, 2),
            (1024, 1, 1),
        ]

        layers = []
        in_ch = ch
        for out, s, n in cfg:
            out = _make_divisible(out * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                layers.append(DepthwiseSeparable1D(in_ch, out, stride))
                in_ch = out

        self.features = nn.Sequential(*layers)
        
        # Add the CBAM block right after feature extraction
        self.attention = CBAMBlock1D(in_ch)
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.attention(x)
        x = self.avgpool(x).squeeze(-1)
        return self.fc(x)


class ResNeXtAttention1D(nn.Module):
    """ResNeXt backbone with SE attention."""
    def __init__(self, num_classes: int = 5, layers: List[int] = None):
        super().__init__()
        if layers is None:
            layers = [3, 4, 6, 3]
        self.in_planes = 64

        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, layers[0], stride=1)
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        
        self.se_block = nn.Sequential(
            nn.Linear(1024, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1024),
            nn.Sigmoid()
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Module:
        strides = [stride] + [1] * (num_blocks - 1)
        layers_list = []
        for s in strides:
            layers_list.append(ResNeXtBottleneck1D(self.in_planes, planes, s))
            self.in_planes = planes * ResNeXtBottleneck1D.expansion
        return nn.Sequential(*layers_list)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x_gap = self.avgpool(x).squeeze(-1)
        weights = self.se_block(x_gap)
        x_gap = x_gap * weights
        
        return self.classifier(x_gap)


# --- Hybrid ResNeXt + MobileNet + Attention architectures ---

class ResNeXtBlock1D(nn.Module):
    """ResNeXt block with cardinality=32, bottleneck width=4."""
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        cardinality = 32
        width_per_group = 4
        width = cardinality * width_per_group

        self.conv1 = nn.Conv1d(in_planes, width, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(width)
        
        self.conv2 = nn.Conv1d(
            width, width, kernel_size=3, stride=stride, padding=1, 
            groups=cardinality, bias=False
        )
        self.bn2 = nn.BatchNorm1d(width)
        
        self.conv3 = nn.Conv1d(width, planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        return F.relu(out)


class BranchResNeXt1D(nn.Module):
    """3-stage ResNeXt branch ending in [batch, 256]."""
    def __init__(self):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # 3 stages progressively doubling channels to 256
        self.layer1 = self._make_layer(64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(256, num_blocks=2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Module:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(ResNeXtBlock1D(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x).squeeze(-1)
        return x


# Quick shape test for BranchResNeXt1D
# x = torch.randn(4, 1, 2048); print(BranchResNeXt1D()(x).shape)  # expect [4, 256]


class MobileNet1DWrapper(nn.Module):
    """Wrapper to safely extract [batch, 1024] from MobileNet1D."""
    def __init__(self):
        super().__init__()
        self.mobilenet = MobileNet1D(num_classes=5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mobilenet.stem(x)
        x = self.mobilenet.features(x)
        x = self.mobilenet.avgpool(x).squeeze(-1)
        return x


class HybridResNeXtMobileNetAttention1D(nn.Module):
    """Fused architecture of MobileNet and ResNeXt with SE attention."""
    def __init__(self, num_classes: int = 5, dropout: float = 0.6):
        super().__init__()
        # Branch 1
        self.branch_mobile = MobileNet1DWrapper()
        # Branch 2
        self.branch_resnext = BranchResNeXt1D()
        
        self.proj_mobile  = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(inplace=True))
        self.proj_resnext = nn.Sequential(nn.Linear(256,  512), nn.ReLU(inplace=True))
        
        # Fused dims
        self.fused_dim = 1024
        
        # 1D Squeeze-and-Excitation on fused channel vectors
        self.se_block = nn.Sequential(
            nn.Linear(self.fused_dim, self.fused_dim // 16),
            nn.ReLU(inplace=True),
            nn.Linear(self.fused_dim // 16, self.fused_dim),
            nn.Sigmoid()
        )
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(self.fused_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_mobile  = self.proj_mobile(self.branch_mobile(x))
        x_resnext = self.proj_resnext(self.branch_resnext(x))
        fused = torch.cat([x_mobile, x_resnext], dim=1)   # shape [batch, 1024]
        
        # Apply SE block
        fused = fused * self.se_block(fused)
        
        return self.classifier(fused)

# x = torch.randn(4, 1, 2048); print(HybridResNeXtMobileNetAttention1D()(x).shape)  # expect [4, 5]


ARCHITECTURES = ("1dcnn", "resnet", "resnext", "efficientnet", "mobilenet", "attentioncnn", "mobilenet_attention", "resnext_attention", "hybrid_resnext_mobilenet_attention")


def build_model(architecture: str, num_classes: int = 5) -> nn.Module:
    """Construct a 1D classification model by name."""
    name = architecture.lower().strip()
    if name in ("1dcnn", "cnn", "baseline"):
        return Bearing1DCNN(num_classes=num_classes)
    if name == "resnet":
        return ResNet1D(num_classes=num_classes)
    if name == "resnext":
        return ResNeXt1D(num_classes=num_classes)
    if name in ("efficientnet", "efficient_net"):
        return EfficientNet1D(num_classes=num_classes)
    if name in ("mobilenet", "mobilenetv1"):
        return MobileNet1D(num_classes=num_classes)
    if name in ("attentioncnn", "attention_cnn"):
        return AttentionCNN1D(num_classes=num_classes)
    if name in ("mobilenet_attention", "mobilenetattention"):
        return MobileNetAttention1D(num_classes=num_classes)
    if name in ("resnext_attention", "resnextattention"):
        return ResNeXtAttention1D(num_classes=num_classes)
    if name in ("hybrid_resnext_mobilenet_attention", "hybrid"):
        return HybridResNeXtMobileNetAttention1D(num_classes=num_classes)
    raise ValueError(
        f"Unknown architecture '{architecture}'. "
        f"Choose one of: {', '.join(ARCHITECTURES)}."
    )
