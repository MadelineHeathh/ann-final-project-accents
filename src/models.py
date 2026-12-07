"""CNN baseline and CNN+Transformer."""
import torch
import torch.nn as nn
import torch.nn.functional as F

# number of frequency bins
from .data import N_MELS

CNN_CHANNELS = [32, 64, 128, 128]


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool_freq, pool_time):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d(kernel_size=(pool_freq, pool_time))

    def forward(self, x):
        filters = self.conv(x)
        normalized = self.bn(filters)
        activated = F.relu(normalized)
        pooled = self.pool(activated)
        return pooled


class CNNEncoder(nn.Module):
    """4 conv blocks. Pools frequency 16x total (2*2*2*2) and time 4x (2*2*1*1)."""

    def __init__(self):
        super().__init__()
        c1, c2, c3, c4 = CNN_CHANNELS
        self.block1 = ConvBlock(1, c1, pool_freq=2, pool_time=2)
        self.block2 = ConvBlock(c1, c2, pool_freq=2, pool_time=2)
        self.block3 = ConvBlock(c2, c3, pool_freq=2, pool_time=1)
        self.block4 = ConvBlock(c3, c4, pool_freq=2, pool_time=1)
        self.out_channels = c4
        # number of frequency bins after 4 blocks of pooling 2x each
        self.out_freq_bands = N_MELS // (total_pool_factor := 2**4)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return x


class AttentionPool(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # turns each time step's feature vector into a scalar weight
        # i.e., how important is this time step for the final classification?
        self.score = nn.Linear(d_model, 1)

    def forward(self, x): # x: [B, T, D]
        # compute attention weights over time steps
        weights = torch.softmax(self.score(x).squeeze(-1), dim=1)
        # weighted sum of features over time steps
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)
        return pooled, weights


class CNNTransformerClassifier(nn.Module):
    """
    CNN -> positional encoding -> 2-layer transformer encoder -> 
    attention pooling -> linear.
    """

    def __init__(self, num_classes, d_model=128, nhead=4, num_layers=2, dropout=0.2, max_len=512):
        super().__init__()
        self.cnn = CNNEncoder()
        flat_dim = self.cnn.out_channels * self.cnn.out_freq_bands
        self.input_proj = nn.Linear(flat_dim, d_model)
        # at this point, we have flattened features of shape [B, T, d_model], 
        # where T is the number of time steps after pooling
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attn_pool = AttentionPool(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        feat = self.cnn(x)
        b, c, f, t = feat.shape
        feat = feat.permute(0, 3, 1, 2).reshape(b, t, c * f)  # [B, T, C*F]
        feat = self.input_proj(feat)
        feat = feat + self.pos_embedding[:, :t, :]
        feat = self.transformer(feat)
        pooled, _ = self.attn_pool(feat)
        return self.classifier(pooled)


class CNNMeanPoolClassifier(nn.Module):
    """Baseline: CNN frontend with mean pooling over time."""

    def __init__(self, num_classes, d_model=128):
        super().__init__()
        self.cnn = CNNEncoder()
        # After pooling, we have self.cnn.out_channels channels and 
        # self.cnn.out_freq_bands frequency bins. We flatten per time 
        # step and project to d_model, then mean pool over time and classify
        flat_dim = self.cnn.out_channels * self.cnn.out_freq_bands
        # fully connected linear layer; project flattened features to d_model
        self.input_proj = nn.Linear(flat_dim, d_model)
        # final linear layer to output logits for num_classes
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x):
        feat = self.cnn(x)
        b, c, f, t = feat.shape
        feat = feat.permute(0, 3, 1, 2).reshape(b, t, c * f)  # [B, T, C*F]
        feat = self.input_proj(feat)
        # mean pool each feature over time dimension
        pooled = feat.mean(dim=1)
        return self.classifier(pooled)


def build_model(name: str, num_classes: int) -> nn.Module:
    if name == "cnn_transformer":
        return CNNTransformerClassifier(num_classes)
    if name == "cnn_meanpool":
        return CNNMeanPoolClassifier(num_classes)
    raise ValueError(f"Unknown model: {name}")
