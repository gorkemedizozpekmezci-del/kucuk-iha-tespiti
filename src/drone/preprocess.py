"""Ön işleme: gri tona çevirme, kontrast germe, Gauss filtresi."""
import cv2
import numpy as np


def resize_keep_aspect(img, width, upscale=False):
    """Genişlik `width`'ten büyükse oranı koruyarak küçült. 0 ise dokunma.

    upscale=True ise daha dar kare büyütülür (ölçek normalleştirmesi, doğrusal ara değerleme, Ders 3): piksel
    parametreleri (yapı elemanı boyları, alan sınırları) width x width*9/16 kareye göre ayarlandı; kare bu kutuya sığana
    kadar büyütülür. 640x360 → 960x540, 640x480 → 720x540; 640x640 gibi zaten yeterince yüksek kareye dokunulmaz (yoksa
    yakın çekim drone alan sınırını aşar)."""
    H, W = img.shape[:2]
    if not width or W == width:
        return img, 1.0
    if W < width:
        if not upscale:
            return img, 1.0
        scale = min(width / W, width * 9 / 16 / H)
        if scale <= 1.0:
            return img, 1.0
        return cv2.resize(img, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_LINEAR), scale
    scale = width / W
    return cv2.resize(img, (width, int(round(H * scale))), interpolation=cv2.INTER_AREA), scale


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
    frame, scale = resize_keep_aspect(frame, cfg.get("resize_width", 0), cfg.get("upscale", False))
    gray = to_gray(frame)
    gray = contrast_stretch(gray, cfg.get("stretch_low_pct", 1.0), cfg.get("stretch_high_pct", 99.0))
    k = cfg.get("blur_ksize", 3)
    if k and k > 1:
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    return gray, scale
