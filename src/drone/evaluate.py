"""Aday üretimi değerlendirmesi: hedef boyutuna göre ayrıştırılmış yakalama oranı.

Bir drone, merkezi bir aday kutunun içinde kalıyorsa ya da IoU eşiği
aşılıyorsa "yakalandı" sayılır. Aday aşamasında kutunun tam oturması değil,
drone'un bir kırpıntıya girmesi önemlidir; bu yüzden ölçüt gevşektir.
"""
from collections import defaultdict

import cv2
import numpy as np

from .boxes import iou

CLUTTER_THR = 16.0  # halkadaki ortalama Sobel büyüklüğü bunun altındaysa "sade" arka plan


def background_clutter(gray, box, work_width=640):
    """Drone'un çevresindeki halkada ortalama gradyan büyüklüğü (arka plan karmaşıklığı).

    Aday üreticiden bağımsız, sabit bir ölçüttür: görüntü 640 genişliğe
    indirilir, Sobel büyüklüğü alınır, kutunun kendisi hariç çevresindeki
    halkanın (her yönden kutu boyu kadar) ortalaması döndürülür.
    """
    s = min(1.0, work_width / gray.shape[1])
    g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    x, y, w, h = (int(round(v * s)) for v in box)
    w, h = max(w, 1), max(h, 1)
    H, W = mag.shape
    x0, y0, x1, y1 = max(x - w, 0), max(y - h, 0), min(x + 2 * w, W), min(y + 2 * h, H)
    ring = mag[y0:y1, x0:x1].sum() - mag[y:y + h, x:x + w].sum()
    n = (y1 - y0) * (x1 - x0) - w * h
    return float(ring / n) if n > 0 else 0.0


def background_tag(clutter):
    return "sade" if clutter < CLUTTER_THR else "karmaşık"

# boyut grupları: kutunun uzun kenarına göre (piksel, orijinal çözünürlük)
SIZE_BINS = [(0, 16, "<16"), (16, 32, "16-32"), (32, 64, "32-64"), (64, 10**9, ">=64")]


def size_bin(box):
    side = max(box[2], box[3])
    for lo, hi, name in SIZE_BINS:
        if lo <= side < hi:
            return name
    return SIZE_BINS[-1][2]


def _inside(px, py, b):
    return b[0] <= px <= b[0] + b[2] and b[1] <= py <= b[1] + b[3]


def is_hit(gt, cand_boxes, iou_thr=0.1, max_ratio=4.0):
    """Drone bu adaylardan biriyle yakalandı mı?

    Yakalandı sayılır: IoU > iou_thr, YA DA kutulardan birinin merkezi
    diğerinin içinde VE uzun kenarlar oranı en fazla `max_ratio`.

    Oran koşulu, ağaçların tamamını kaplayan dev bir adayın içindeki drone'u
    "yakalamış" saymasını engeller: öyle bir kırpıntıda drone 64x64'te
    birkaç piksele düşer ve sınıflandırıcı onu göremez.
    """
    gx, gy = gt[0] + gt[2] / 2, gt[1] + gt[3] / 2
    gs = max(gt[2], gt[3])
    for b in cand_boxes:
        if iou(b, gt) > iou_thr:
            return True
        bs = max(b[2], b[3])
        if not (1 / max_ratio <= bs / gs <= max_ratio):
            continue
        if _inside(gx, gy, b) or _inside(b[0] + b[2] / 2, b[1] + b[3] / 2, gt):
            return True
    return False


class RecallMeter:
    """Kare kare beslenir; sonunda boyut grubuna göre yakalama oranı ve aday sayısı verir."""

    def __init__(self):
        self.hits = defaultdict(int)
        self.total = defaultdict(int)
        self.tag_hits = defaultdict(int)
        self.tag_total = defaultdict(int)
        self.n_cands = []

    def update(self, gt_boxes, cand_boxes, tags=None):
        self.n_cands.append(len(cand_boxes))
        for i, gt in enumerate(gt_boxes):
            b = size_bin(gt)
            h = is_hit(gt, cand_boxes)
            self.total[b] += 1
            self.hits[b] += h
            if tags:
                self.tag_total[tags[i]] += 1
                self.tag_hits[tags[i]] += h

    def summary(self):
        rows = []
        for _, _, name in SIZE_BINS:
            if self.total[name]:
                rows.append((name, self.total[name], self.hits[name] / self.total[name]))
        tot = sum(self.total.values())
        rows.append(("toplam", tot, sum(self.hits.values()) / tot if tot else float("nan")))
        return rows, float(np.mean(self.n_cands)) if self.n_cands else 0.0

    def print(self, title=""):
        rows, mean_c = self.summary()
        if title:
            print(f"== {title}")
        print(f"{'boyut':>8} {'adet':>7} {'yakalama':>9}")
        for name, n, r in rows:
            print(f"{name:>8} {n:>7} {r:>9.1%}")
        if self.tag_total:
            print(f"{'arka plan':>9} {'adet':>6} {'yakalama':>9}")
            for t in sorted(self.tag_total):
                print(f"{t:>9} {self.tag_total[t]:>6} {self.tag_hits[t] / self.tag_total[t]:>9.1%}")
        print(f"kare başına ortalama aday: {mean_c:.1f}")
