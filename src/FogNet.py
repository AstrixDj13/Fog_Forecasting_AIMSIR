import torch
import torch.nn as nn
from FogNetConfig import *

class FogNetGroup(nn.Module):
    def __init__(self, in_channels, depth, filters):
        super().__init__()
        self.spectral_dense = SpectralDenseBlock(in_channels)
        dense_out_channels = in_channels + 36
        
        self.spec_conv = nn.Conv3d(dense_out_channels, filters, kernel_size=(depth, 1, 1))
        self.spec_bn = nn.BatchNorm3d(filters)
        self.spec_prelu = nn.PReLU()
        self.spec_attn = SpectralAttentionBlock(filters)
        
        self.spatial_dense = SpatialDenseBlock(filters)
        self.spatial_attn = SpatialAttentionBlock(filters + 36)

    def forward(self, x):
        x = self.spectral_dense(x)
        x = self.spec_conv(x)
        x = self.spec_bn(x)
        x = self.spec_prelu(x)
        spec_A = self.spec_attn(x)
        
        spat_out = self.spatial_dense(spec_A)
        spat_A = self.spatial_attn(spat_out)
        return spec_A, spat_A

class FogNet(nn.Module):
    def __init__(self, input_nam_G1_shape, input_nam_G2_shape, input_nam_G3_shape, input_nam_G4_shape, input_nam_mixed_shape, input_mur_shape, filters, dropout, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.filters = filters
        self.dropout = dropout
        
        # PyTorch shapes are (N, C, D, H, W)
        # So depth is at dimension 2
        g1_depth = input_nam_G1_shape[1] # Actually shape tuple is (C, D, H, W) without batch. So D is index 1.
        g2_depth = input_nam_G2_shape[1]
        g3_depth = input_nam_G3_shape[1]
        g4_depth = input_nam_G4_shape[1]
        mixed_depth = input_nam_mixed_shape[1]
        
        # MUR Branch
        self.mur_block = SSTDilationBlock(1)
        self.mur_pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 3, 3))
        self.mur_conv2 = nn.Conv3d(48, 32, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.mur_bn2 = nn.BatchNorm3d(32)
        self.mur_prelu2 = nn.PReLU()
        self.mur_pool2 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        
        self.mur_conv3 = nn.Conv3d(32, 1, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.mur_bn3 = nn.BatchNorm3d(1)
        self.mur_prelu3 = nn.PReLU()
        self.mur_pool3 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        
        # Groups
        self.g1 = FogNetGroup(1, g1_depth, filters)
        self.g2 = FogNetGroup(1, g2_depth, filters)
        self.g3 = FogNetGroup(1, g3_depth, filters)
        self.g4 = FogNetGroup(1, g4_depth, filters)
        self.mixed_g = FogNetGroup(1, mixed_depth + 1, filters) # MUR adds 1 to depth
        
        # Multi Dilation
        self.spec_multi = NAMDilationBlock(filters)
        self.spat_multi = NAMDilationBlock(filters + 36)
        
        self.spec_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.spat_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        
        self.spec_drop = nn.Dropout(dropout)
        self.spat_drop = nn.Dropout(dropout)
        
        # Final classification
        # Dilation outputs 48 channels each. Total = 96
        self.classifier = nn.Linear(96, num_classes)

    def forward(self, x_g1, x_g2, x_g3, x_g4, x_mixed, x_mur):
        # MUR Branch
        mur = self.mur_block(x_mur)
        mur = self.mur_pool1(mur)
        mur = self.mur_prelu2(self.mur_bn2(self.mur_conv2(mur)))
        mur = self.mur_pool2(mur)
        mur = self.mur_prelu3(self.mur_bn3(self.mur_conv3(mur)))
        mur = self.mur_pool3(mur)
        
        # Mixed Branch
        # mixed is (N, 1, D, 32, 32), mur is (N, 1, 1, 32, 32)
        x_mixed = torch.cat([x_mixed, mur], dim=2)
        
        spec_1, spat_1 = self.g1(x_g1)
        spec_2, spat_2 = self.g2(x_g2)
        spec_3, spat_3 = self.g3(x_g3)
        spec_4, spat_4 = self.g4(x_g4)
        spec_m, spat_m = self.mixed_g(x_mixed)
        
        # Concat along depth (dim=2)
        spec_all = torch.cat([spec_1, spec_2, spec_3, spec_4, spec_m], dim=2)
        spat_all = torch.cat([spat_1, spat_2, spat_3, spat_4, spat_m], dim=2)
        
        spec_multi = self.spec_multi(spec_all)
        spat_multi = self.spat_multi(spat_all)
        
        spec_pool = self.spec_pool(spec_multi).view(x_g1.size(0), -1)
        spat_pool = self.spat_pool(spat_multi).view(x_g1.size(0), -1)
        
        spec_out = self.spec_drop(spec_pool)
        spat_out = self.spat_drop(spat_pool)
        
        final_concat = torch.cat([spec_out, spat_out], dim=1) # Concat along channel/feature dim
        
        out = self.classifier(final_concat)
        
        # No softmax because PyTorch CrossEntropyLoss expects raw logits
        return out
