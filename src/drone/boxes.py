"""Kutu yardımcıları. Kutu biçimi: (x, y, w, h) piksel."""
import numpy as np


def iou(a, b):
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, scores, iou_thr=0.3):
    """Skoru yüksek kutuyu tut, onunla fazla örtüşenleri at. Tutulan indeksleri döndürür."""
    order = np.argsort(scores)[::-1]
    keep = []
    for i in order:
        if all(iou(boxes[i], boxes[j]) <= iou_thr for j in keep):
            keep.append(int(i))
    return keep


def expand_box(box, pad_ratio, min_size, img_w, img_h):
    """Kutuyu merkezini koruyarak kare hâline getir, bağlam için genişlet, görüntüye sığdır."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + 2 * pad_ratio)
    side = max(side, min_size)
    side = min(side, img_w, img_h)
    x0 = int(round(min(max(cx - side / 2, 0), img_w - side)))
    y0 = int(round(min(max(cy - side / 2, 0), img_h - side)))
    s = int(round(side))
    return x0, y0, s, s


def scale_box(box, s):
    """İşlenmiş (küçültülmüş) görüntüdeki kutuyu orijinal boyuta geri ölçekle."""
    return tuple(int(round(v / s)) for v in box)
