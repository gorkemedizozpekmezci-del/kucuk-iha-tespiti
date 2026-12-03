"""Kırpıntı veri seti: manifest.csv'den okur, belleğe yükler, eğitimde veri artırma uygular."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from .weather import augment_crop

ROOT = Path(__file__).resolve().parents[2]
CROPS_DIR = ROOT / "data" / "crops"

# ImageNet istatistikleri yerine basit [-1, 1] ölçekleme: model sıfırdan eğitiliyor
MEAN, STD = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]


class RandomDownUp:
    """Uzaklık benzetimi: kırpıntıyı rastgele s x s'e küçültüp yeniden 64x64'e büyüt.

    Yakın çekim, net nesneler ile uzaktaki bulanık nesneler arasındaki çözünürlük
    farkını azaltır; model "net ve büyük = drone" gibi kaynağa özgü bir ipucuna
    dayanamaz.
    """

    def __init__(self, p=0.5, min_size=16, max_size=48):
        self.p, self.min_size, self.max_size = p, min_size, max_size

    def __call__(self, img):
        if torch.rand(1).item() >= self.p:
            return img
        s = int(torch.randint(self.min_size, self.max_size + 1, (1,)).item())
        h, w = img.shape[-2:]
        x = img.unsqueeze(0).float()
        x = torch.nn.functional.interpolate(x, size=(s, s), mode="area")
        x = torch.nn.functional.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        return tv_tensors.Image(x.squeeze(0).round().clamp(0, 255).to(img.dtype))


def train_transform(downscale=False):
    """Veri artırma (Derin Öğrenmeye Giriş: düzenlileştirme).

    Drone/kuş yukarıdan aşağıya da görülebildiği için yatay çevirme ve küçük
    döndürme güvenli; parlaklık/kontrast değişimi farklı hava koşullarını,
    küçük ölçek/öteleme ise aday kutusunun tam oturmamasını taklit eder.
    `downscale=True` ise uzaklık benzetimi (RandomDownUp) de eklenir.
    """
    steps = [v2.ToImage()]
    if downscale:
        steps.append(RandomDownUp())
    steps += [
        v2.RandomHorizontalFlip(),
        v2.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15)),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ]
    return v2.Compose(steps)


def eval_transform():
    return v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])


def load_manifest(classes, root=CROPS_DIR):
    m = pd.read_csv(root / "manifest.csv")
    return m[m["label"].isin(classes)].reset_index(drop=True)


class CropDataset(Dataset):
    """Bir bölümün kırpıntılarını RGB uint8 dizisi olarak belleğe alır (64x64x3 ~ 12 KB/örnek)."""

    def __init__(self, split, classes, transform=None, root=CROPS_DIR, weather_p=0.0, seed=0):
        m = load_manifest(classes, root)
        self.meta = m[m["split"] == split].reset_index(drop=True)
        self.classes = list(classes)
        self.labels = np.array([self.classes.index(c) for c in self.meta["label"]], dtype=np.int64)
        self.images = np.stack([
            cv2.cvtColor(cv2.imread(str(root / p)), cv2.COLOR_BGR2RGB) for p in self.meta["path"]
        ])
        self.transform = transform or eval_transform()
        # kötü hava veri artırması (src/drone/weather.py: augment_crop); yalnız eğitimde
        self.weather_p = weather_p
        self.rng = np.random.default_rng(seed)
        self.bg_idx = self.classes.index("background") if "background" in self.classes else -1

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]
        if self.weather_p and self.rng.random() < self.weather_p:
            img = augment_crop(img, self.rng, center_flake=self.labels[i] == self.bg_idx)
        return self.transform(img), self.labels[i]

    def class_counts(self):
        return np.bincount(self.labels, minlength=len(self.classes))

    def source_balanced_weights(self):
        """Her (kaynak, sınıf) grubunun toplam ağırlığı eşit olacak örnek ağırlıkları.

        Örn. 667 Mendeley kuşu ile 6.755 FBD kuşu eğitimde eşit sıklıkta görülür.
        """
        key = self.meta["source"] + "|" + self.meta["label"]
        counts = key.map(key.value_counts())
        return (1.0 / counts).to_numpy(dtype=np.float64)
