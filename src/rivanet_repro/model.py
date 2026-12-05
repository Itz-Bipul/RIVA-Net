"""Exact model-class AST from the fitted RIVA-Net source. No training side effects."""

from torch import nn
import torch
import timm

BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"
DROP_PATH = 0.1
HEAD_DROPOUT = 0.3
DEBUG = False
K = 8


class RIVANet(nn.Module):
    """Shared ConvNeXt-T encoder; context enters as a gated residual on the standard-crop feature."""

    def __init__(self, pretrained=True, classes=K):
        super().__init__()
        self.encoder = timm.create_model(
            BACKBONE,
            pretrained=pretrained and (not DEBUG),
            num_classes=0,
            drop_path_rate=DROP_PATH,
        )
        d = self.encoder.num_features
        self.context_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.gate = nn.Sequential(
            nn.Linear(2 * d, d // 4), nn.GELU(), nn.Linear(d // 4, 1)
        )
        nn.init.constant_(self.gate[-1].bias, -2.0)
        self.norm = nn.LayerNorm(d)
        self.dropout = nn.Dropout(HEAD_DROPOUT)
        self.head = nn.Linear(d, classes)

    def forward(self, standard, context):
        fs = self.encoder(standard)
        fc = self.encoder(context)
        g = torch.sigmoid(self.gate(torch.cat([fs, fc], 1)))
        z = fs + g * self.context_proj(fc)
        return self.head(self.dropout(self.norm(z)))

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("encoder.")]
