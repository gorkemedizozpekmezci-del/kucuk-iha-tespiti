"""Aday kırpıntılarını sınıflandıran hafif evrişimsel sinir ağı.

Mimari (Derin Öğrenmeye Giriş dersindeki genel CNN yapısı):
  [Evrişim 3x3 -> BatchNorm -> ReLU] x2 -> MaxPool 2x2      (her blokta)
  varsayılan (dar): 64x64x3 -> 32x32x16 -> 16x16x32 -> 8x8x64 -> 4x4x64
  geniş           : 64x64x3 -> 32x32x32 -> 16x16x64 -> 8x8x128 -> 4x4x128
  -> Global Average Pooling -> Dropout -> Tam bağlı katman -> (softmax)

Global average pooling, büyük tam bağlı katmanın yerini alır; parametre
sayısı küçük kalır (dar ~0,15 M, geniş ~0,58 M) ve aşırı öğrenme riski azalır.
"""
import torch
from torch import nn


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class DroneNet(nn.Module):
    def __init__(self, num_classes=2, widths=(32, 64, 128, 128), dropout=0.3):
        super().__init__()
        layers, c = [], 3
        for w in widths:
            layers.append(conv_block(c, w))
            c = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model):
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6


if __name__ == "__main__":
    m = DroneNet(3)
    print(m)
    print(f"parametre: {count_params(m):,}  boyut: {model_size_mb(m):.2f} MB")
    print(m(torch.zeros(2, 3, 64, 64)).shape)
