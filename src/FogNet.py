"""
FogNet (Kamangir et al., 2021), Section 2.4.5 and Fig. 6.

Each of the 5 predictor groups is processed by two parallel branches:
  variable-wise: dense block (1x1x9) -> 1x1xDepth reduction -> variable attention
  spatial-wise:  1x1xDepth reduction -> dense block (3x3x1) -> spatial attention
The 5 variable-wise outputs and the 5 spatial-wise outputs are concatenated along
the variable axis (32 x 32 x 5 x 48 each), passed through one multiscale dilated
block per branch (-> 144 maps), globally average pooled, concatenated (288
features) and classified.

Group 5 is the sea-surface cube (SST, DPT-SST, TMP-SST). It arrives at 32 x 32,
is resampled to the paper's 384 x 384 grid with bicubic interpolation (Section
2.4.7; done here rather than on disk to keep the stored cubes small), and is then
reduced back to 32 x 32 by the Group 5 dimension reduction of Fig. 6.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from FogNetConfig import (DENSE_LAYERS, GROWTH_RATE, VariableDenseBlock, SpatialDenseBlock,
                          DimensionReduction, VariableAttention, SpatialAttention,
                          MultiscaleDilatedBlock, SSTDimensionReduction)

SST_GRID = 384   # high-resolution grid of Group 5 (paper Section 2.4.7)


class FogNetGroup(nn.Module):
    """Double-branch feature extraction for one predictor group of depth `depth`."""
    def __init__(self, depth, filters):
        super().__init__()
        dense_out = DENSE_LAYERS * GROWTH_RATE

        self.var_dense = VariableDenseBlock(1)
        self.var_reduce = DimensionReduction(dense_out, filters, depth)
        self.var_attn = VariableAttention(filters)

        self.spat_reduce = DimensionReduction(1, 1, depth)
        self.spat_dense = SpatialDenseBlock(1)
        self.spat_attn = SpatialAttention()

    def forward(self, x):
        # x: (N, 1, D, 32, 32)
        var = self.var_attn(self.var_reduce(self.var_dense(x)))       # (N, F,  1, 32, 32)
        spat = self.spat_attn(self.spat_dense(self.spat_reduce(x)))   # (N, 48, 1, 32, 32)
        return var, spat


class FogNet(nn.Module):
    def __init__(self, input_G1_shape, input_G2_shape, input_G3_shape, input_G4_shape,
                 input_G5_shape, filters, dropout, num_classes):
        super().__init__()
        # Shapes are (C, D, H, W) without the batch dimension; D is the group depth.
        self.sst_reduce = SSTDimensionReduction()

        self.g1 = FogNetGroup(input_G1_shape[1], filters)
        self.g2 = FogNetGroup(input_G2_shape[1], filters)
        self.g3 = FogNetGroup(input_G3_shape[1], filters)
        self.g4 = FogNetGroup(input_G4_shape[1], filters)
        self.g5 = FogNetGroup(input_G5_shape[1], filters)

        self.var_dilated = MultiscaleDilatedBlock(filters, filters)
        self.spat_dilated = MultiscaleDilatedBlock(DENSE_LAYERS * GROWTH_RATE, filters)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * 3 * filters, num_classes)

    def forward(self, x_g1, x_g2, x_g3, x_g4, x_g5):
        # Group 5: (N, 1, D, 32, 32) -> bicubic (N, 1, D, 384, 384) -> reduction (N, 1, D, 32, 32)
        n, c, d, h, w = x_g5.shape
        x_g5 = F.interpolate(x_g5.reshape(n, c * d, h, w), size=(SST_GRID, SST_GRID),
                             mode='bicubic', align_corners=False).reshape(n, c, d, SST_GRID, SST_GRID)
        x_g5 = self.sst_reduce(x_g5)

        outs = [g(x) for g, x in zip((self.g1, self.g2, self.g3, self.g4, self.g5),
                                     (x_g1, x_g2, x_g3, x_g4, x_g5))]
        var_all = torch.cat([v for v, _ in outs], dim=2)    # (N, F,  5, 32, 32)
        spat_all = torch.cat([s for _, s in outs], dim=2)   # (N, 48, 5, 32, 32)

        var_feat = self.pool(self.var_dilated(var_all)).flatten(1)     # (N, 3F)
        spat_feat = self.pool(self.spat_dilated(spat_all)).flatten(1)  # (N, 3F)

        features = self.dropout(torch.cat([var_feat, spat_feat], dim=1))
        # Raw logits; CrossEntropyLoss applies the softmax.
        return self.classifier(features)
