import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectralAttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool3d((1, 1, 1))
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dense = nn.Linear(in_channels, in_channels)

    def forward(self, x):
        max_out = self.maxpool(x).view(x.size(0), -1)
        avg_out = self.avgpool(x).view(x.size(0), -1)
        sum_out = max_out + avg_out
        attn = torch.sigmoid(self.dense(sum_out))
        attn = attn.view(x.size(0), -1, 1, 1, 1)
        return x * attn

class SpatialAttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # Concat max and avg pool along depth (dim=2), so depth goes from 1 to 2
        # Then Conv3d over depth to bring it back to 1, out_channels=1
        self.conv = nn.Conv3d(in_channels=in_channels, out_channels=1, kernel_size=(2, 1, 1))

    def forward(self, x):
        # x is (N, C, D, H, W) where D=1
        max_pool = F.max_pool3d(x, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        avg_pool = F.avg_pool3d(x, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        concat = torch.cat([max_pool, avg_pool], dim=2)
        attn = self.conv(concat)
        return x * attn

class SpectralDenseFactor(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.bn = nn.BatchNorm3d(in_channels)
        self.conv = nn.Conv3d(in_channels, 12, kernel_size=(7, 1, 1), padding=(3, 0, 0))
        self.prelu = nn.PReLU()

    def forward(self, x):
        return self.prelu(self.conv(self.bn(x)))

class SpectralDenseBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.factor1 = SpectralDenseFactor(in_channels)
        self.factor2 = SpectralDenseFactor(in_channels + 12)
        self.factor3 = SpectralDenseFactor(in_channels + 24)

    def forward(self, x):
        out1 = self.factor1(x)
        concat1 = torch.cat([x, out1], dim=1)
        out2 = self.factor2(concat1)
        concat2 = torch.cat([concat1, out2], dim=1)
        out3 = self.factor3(concat2)
        concat3 = torch.cat([concat2, out3], dim=1)
        return concat3

class SpectralDenseReduction(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.bn = nn.BatchNorm3d(in_channels)
        self.conv = nn.Conv3d(in_channels, 12, kernel_size=(9, 1, 1), padding=(4, 0, 0))
        self.prelu = nn.PReLU()

    def forward(self, x):
        return self.prelu(self.conv(self.bn(x)))

class SpectralDenseBlockR(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.factor1 = SpectralDenseReduction(in_channels)
        self.factor2 = SpectralDenseReduction(in_channels + 12)
        self.factor3 = SpectralDenseReduction(in_channels + 24)

    def forward(self, x):
        out1 = self.factor1(x)
        concat1 = torch.cat([x, out1], dim=1)
        out2 = self.factor2(concat1)
        concat2 = torch.cat([concat1, out2], dim=1)
        out3 = self.factor3(concat2)
        concat3 = torch.cat([concat2, out3], dim=1)
        return concat3

class SpatialDenseFactor(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, 12, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.prelu = nn.PReLU()

    def forward(self, x):
        return self.prelu(self.conv(x))

class SpatialDenseBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.factor1 = SpatialDenseFactor(in_channels)
        self.factor2 = SpatialDenseFactor(in_channels + 12)
        self.factor3 = SpatialDenseFactor(in_channels + 24)

    def forward(self, x):
        out1 = self.factor1(x)
        concat1 = torch.cat([x, out1], dim=1)
        out2 = self.factor2(concat1)
        concat2 = torch.cat([concat1, out2], dim=1)
        out3 = self.factor3(concat2)
        concat3 = torch.cat([concat2, out3], dim=1)
        return concat3

class SSTDilationBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.bn = nn.BatchNorm3d(in_channels)
        self.conv1 = nn.Conv3d(in_channels, 16, kernel_size=(1, 3, 3), dilation=(1, 1, 1), padding=(0, 1, 1))
        self.prelu1 = nn.PReLU()
        self.conv2 = nn.Conv3d(in_channels, 16, kernel_size=(1, 3, 3), dilation=(1, 3, 3), padding=(0, 3, 3))
        self.prelu2 = nn.PReLU()
        self.conv3 = nn.Conv3d(in_channels, 16, kernel_size=(1, 3, 3), dilation=(1, 5, 5), padding=(0, 5, 5))
        self.prelu3 = nn.PReLU()

    def forward(self, x):
        x_norm = self.bn(x)
        out1 = self.prelu1(self.conv1(x_norm))
        out2 = self.prelu2(self.conv2(x_norm))
        out3 = self.prelu3(self.conv3(x_norm))
        return torch.cat([out1, out2, out3], dim=1)

class GroupDilationBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.bn = nn.BatchNorm3d(in_channels)
        self.conv1 = nn.Conv3d(in_channels, 16, kernel_size=(3, 3, 3), dilation=(1, 1, 1), padding=(1, 1, 1))
        self.prelu1 = nn.PReLU()
        self.conv2 = nn.Conv3d(in_channels, 16, kernel_size=(3, 3, 3), dilation=(3, 3, 3), padding=(3, 3, 3))
        self.prelu2 = nn.PReLU()
        self.conv3 = nn.Conv3d(in_channels, 16, kernel_size=(3, 3, 3), dilation=(5, 5, 5), padding=(5, 5, 5))
        self.prelu3 = nn.PReLU()

    def forward(self, x):
        x_norm = self.bn(x)
        out1 = self.prelu1(self.conv1(x_norm))
        out2 = self.prelu2(self.conv2(x_norm))
        out3 = self.prelu3(self.conv3(x_norm))
        return torch.cat([out1, out2, out3], dim=1)
