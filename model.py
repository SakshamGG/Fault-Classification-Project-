import torch
import torch.nn as nn
import torch.nn.functional as F


class Bearing1DCNN(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()

        # Conv1D(1 → 32, kernel=3) + BN + ReLU + MaxPool
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        # Conv1D(32 → 64, kernel=3) + BN + ReLU + MaxPool
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        # Conv1D(64 → 128, kernel=3) + GlobalAveragePooling
        self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # Dense(128 → 64) + Dropout
        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(p=0.5)

        # Dense(64 → num_classes)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 1, L)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = F.relu(x)
        x = self.global_avg_pool(x)  # (N, 128, 1)
        x = x.squeeze(-1)  # (N, 128)

        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)  # (N, num_classes)
        return x

