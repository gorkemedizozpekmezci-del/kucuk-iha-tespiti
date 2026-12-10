"""Görüş koşulu tahmini ve uyarlanabilir iyileştirme (kötü hava / düşük ışık).

Her karede, küçültülmüş gri görüntüden ucuz istatistikler çıkarılır ve koşula göre aday üretiminden önce
bir iyileştirme seçilir:

  ölçüt                       nasıl                                                     koşul
  parlaklık                   gri ton medyanı                                           düşük -> gece
  gürültü (σ)                 Immerkær (1996): Laplace benzeri çekirdeğe yanıtın        yalnız gösterilir: kar
                              ortalama mutlak değeri                                    taneleri de yükseltir
  kontrast                    yüzdelik aralığı (p99 - p1)                               düşük (ve parlak) -> sis
  yağış                       iki ardışık karede yerini değiştiren küçük parlak         çok -> yağmur / kar
                              lekelerin (top-hat) sayısı, son 9 karenin medyanı

  iyileştirme
  gece  : medyan filtresi (tuz-biber benzeri sensör gürültüsü, Ders 7-8) + CLAHE (Ders 6)
  sis   : CLAHE: görüntüyü bloklara bölüp her blokta histogram eşitleme; uzaktaki (sisli) gökyüzünün
          yerel kontrastını geri kazanır
  yağış : zamansal minimum: min(I_t, I_{t-1}). Hareket eden parlak kar tanesi / yağmur çizgisi iki karede
          aynı pikselde olmadığı için silinir, gökyüzündeki koyu drone kalır. Morfolojik aşınmanın
          (erozyon) zaman eksenindeki karşılığıdır. Ayrıca tek kare yolunda yalnız koyu lekeler (black-hat)
          aranır, çünkü kar taneleri parlaktır.
Eşikler temiz DUT videolarında ve yapay hava ile ayarlanmıştır (bkz. docs/deney_notlari.md).

Ölçüm sonucu (scripts/eval_weather.py): zamansal minimum hafif / orta kar ve yağmurda duyarlılığı 11-19 puan
artırdı. Gece için medyan + CLAHE ve sis için CLAHE ise duyarlılığı düşürdü (CLAHE karanlıkta gürültüyü de
büyütüyor, aday yakalama azalıyor); bu yüzden varsayılan olarak kapalıdır (night_fix, fog_fix). Gece ve sis
yalnız gösterilir; gecedeki asıl kazanç kötü hava artırmasıyla ince ayarlanan CNN'den gelir.
"""
import cv2
import numpy as np

LABELS = {"normal": "NORMAL", "gece": "GECE / DÜŞÜK IŞIK", "sis": "SİS / PUS", "yagis": "YAĞMUR / KAR"}
_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def noise_sigma(gray):
    """Immerkær (1996) gürültü tahmini: σ ≈ sqrt(π/2) / (6 (W-2)(H-2)) · Σ |I * N|."""
    r = cv2.filter2D(gray.astype(np.float32), -1, _IMMERKAER)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(r).mean() / 6.0)


def bright_blobs(gray, se=5, k=6.0):
    """Küçük parlak lekelerin merkezleri (top-hat + sigma eşik + bağlı bileşenler)."""
    r = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (se, se)))
    t = float(r.mean() + k * r.std())
    n, _, stats, cent = cv2.connectedComponentsWithStats((r > max(t, 12)).astype(np.uint8))
    keep = (stats[1:, cv2.CC_STAT_AREA] >= 2) & (stats[1:, cv2.CC_STAT_AREA] <= 60)
    return cent[1:][keep]


class Visibility:
    """Kare kare çağrılır: koşulu tahmin eder, iyileştirilmiş gri görüntüyü döndürür."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.prev_small = None
        self.prev_gray = None
        self.state = {"kosul": "normal"}
        self.hist = []  # koşul kararının titrememesi için son kararlar
        self.moving_hist = []

    def reset(self):
        self.prev_small = self.prev_gray = None
        self.state = {"kosul": "normal"}
        self.hist = []
        self.moving_hist = []

    @staticmethod
    def small_gray(frame):
        """Koşul tahmini için ham (kontrast germesiz) 320 px genişlikte gri görüntü."""
        small = cv2.resize(frame, (320, int(320 * frame.shape[0] / frame.shape[1])), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

    def estimate(self, small):
        c = self.cfg
        bright = float(np.median(small))
        sigma = noise_sigma(small)
        p1, p99 = np.percentile(small, (1, 99))
        contrast = float(p99 - p1)
        moving = 0.0
        blobs = bright_blobs(small)
        if self.prev_small is not None and len(blobs):
            prev = bright_blobs(self.prev_small)
            if len(prev):
                d = np.sqrt(((blobs[:, None, :] - prev[None, :, :]) ** 2).sum(-1)).min(1)
                moving = float((d > 1.5).sum())   # yerini değiştiren lekeler
            else:
                moving = float(len(blobs))
        self.prev_small = small
        mpx = small.size / 1e6
        self.moving_hist = (self.moving_hist + [moving / mpx])[-9:]
        moving_per_mpx = float(np.median(self.moving_hist))   # tek karelik sıçramalar karar vermesin
        if bright < c["night_brightness"]:
            k = "gece"
        elif moving_per_mpx > c["precip_blobs_per_mpx"]:
            k = "yagis"
        elif contrast < c["fog_contrast"] and bright > c.get("fog_min_brightness", 90):
            k = "sis"
        else:
            k = "normal"
        self.hist = (self.hist + [k])[-c.get("smooth", 5):]
        kosul = max(set(self.hist), key=self.hist.count)   # son kararların çoğunluğu
        self.state = {"kosul": kosul, "parlaklik": bright, "gurultu": sigma, "kontrast": contrast,
                      "yagis_leke": moving_per_mpx}
        return kosul

    def __call__(self, gray, frame):
        """gray: ön işlenmiş gri görüntü; frame: ham kare (koşul tahmini için). (iyileştirilmiş gri, koşul)."""
        mode = self.cfg.get("mode", "auto")
        kosul = self.estimate(self.small_gray(frame)) if mode == "auto" else mode
        if mode != "auto":
            self.state = {"kosul": kosul}
        out = gray
        if kosul == "gece" and self.cfg.get("night_fix", False):
            out = cv2.medianBlur(out, 5)
            out = cv2.createCLAHE(self.cfg["clahe_clip"], (8, 8)).apply(out)
        elif kosul == "gece" and self.cfg.get("night_denoise"):
            # gece: yalnız gürültü azaltma (CLAHE yok). Karanlıkta sensör gürültüsü kare farkını bastırıp bina önündeki
            # drone'u aday listesinden düşürüyor; Gauss / medyan filtresi gürültünün standart sapmasını küçültür (Ders 7-8)
            # Ölçüm: ayar videolarında (09, 11, 14) gauss:5 yoğun gecede tespiti %13 -> %33 yaptı, ama test videolarında
            # yoğun gece duyarlılığı düştü (0,631 -> 0,565; aday yakalama 0,707 -> 0,647). Bu yüzden varsayılan olarak kapalıdır.
            kind, k = str(self.cfg["night_denoise"]).split(":") if ":" in str(self.cfg["night_denoise"])                 else ("gauss", self.cfg["night_denoise"])
            k = int(k) | 1
            out = cv2.medianBlur(out, k) if kind == "median" else cv2.GaussianBlur(out, (k, k), 0)
        elif kosul == "sis" and self.cfg.get("fog_fix", False):
            out = cv2.createCLAHE(self.cfg["clahe_clip"], (8, 8)).apply(out)
        elif kosul == "yagis":
            if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
                out = cv2.min(gray, self.prev_gray)
        self.prev_gray = gray
        return out, kosul
