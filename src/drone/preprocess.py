"""Ön işleme: gri tona çevirme, kontrast germe, Gauss filtresi."""
import cv2
import numpy as np


def resize_keep_aspect(img, width):
    """Genişlik `width`'ten büyükse oranı koruyarak küçült (büyütme yapılmaz). 0 ise dokunma."""
    if not width or img.shape[1] <= width:
        return img, 1.0
    scale = width / img.shape[1]
    h = int(round(img.shape[0] * scale))
    return cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA), scale


def to_gray(img):
    """BGR -> gri ton (Ders 2, 4)."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def contrast_stretch(gray, low_pct=1.0, high_pct=99.0):
    """Yüzdelik tabanlı doğrusal kontrast germe (Ders 5).

    Ders 5'teki min-maks germe tek bir aykırı piksele duyarlıdır; burada
    min/maks yerine alt/üst yüzdelikler kullanılır. Yüzdelikler histogramın
    kümülatif dağılımından (CDF, Ders 6) bulunur; sıralama gerekmez.
    Dönüşüm 256 elemanlı bir tabloyla (LUT) tek geçişte uygulanır.
    """
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    cdf = np.cumsum(hist) / hist.sum()
    lo = int(np.searchsorted(cdf, low_pct / 100.0))
    hi = int(np.searchsorted(cdf, high_pct / 100.0))
    if hi - lo < 1:
        return gray.copy()
    lut = np.clip((np.arange(256, dtype=np.float32) - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(gray, lut)


def preprocess(frame, cfg):
    """Kareyi aday üretimine hazırla. (işlenmiş gri görüntü, ölçek) döndürür."""
    frame, scale = resize_keep_aspect(frame, cfg.get("resize_width", 0))
    gray = to_gray(frame)
    gray = contrast_stretch(gray, cfg.get("stretch_low_pct", 1.0), cfg.get("stretch_high_pct", 99.0))
    k = cfg.get("blur_ksize", 3)
    if k and k > 1:
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    return gray, scale
