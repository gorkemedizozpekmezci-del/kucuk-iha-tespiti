"""Düşük kaliteli kamera benzetimi: güvenlik kamerası ve web kamerası gibi ucuz kaynaklar için dayanıklılık testi.

Elimizdeki videolar iyi kameralarla, 720p / 1080p ve hafif sıkıştırmayla çekildi. Sistem güvenlik kamerası ya da
bilgisayar kamerasıyla da çalışacaksa bu kaynakların tipik bozulmaları ölçülmelidir. Bu modül aynı videolara kontrollü,
tohumlu bozulmalar ekler (src/drone/weather.py ile aynı yaklaşım):

  jpeg       : blok sıkıştırma bozulması (kalite 40 / 20 / 10). Güvenlik kameralarının H.264 akışındaki bloklanmanın
               yaklaşık karşılığı (kareler arası sıkıştırma etkisi benzetilmez).
  cozunurluk : düşük çözünürlüklü algılayıcı: kare 480 / 360 / 240 piksel yüksekliğe küçültülür.
  bulaniklik : hareket bulanıklığı (uzun pozlama, titreşim): video boyunca sabit, rastgele yönlü doğrusal çekirdek,
               1920 piksel genişlikte 7 / 13 / 21 piksel.
  gurultu    : ucuz algılayıcının gündüz gürültüsü (Gauss, std 4 / 8 / 14 gri düzey).
  fps        : düşük kare hızı: her 2. / 3. / 5. kare (25 kare/sn → 12,5 / 8,3 / 5); kare farkında drone daha çok yer
               değiştirir, zamansal doğrulama aynı sayıda kareyle daha uzun süreye yayılır.
Profiller (tek şiddet, birkaç bozulma birlikte):
  web_kamerasi      : 720p, JPEG 60, bulanıklık 5 px, gürültü 3, tam kare hızı
  guvenlik_kamerasi : 360p alt akış, JPEG 20, bulanıklık 7 px, gürültü 6, 12,5 kare/sn

Sıra gerçek kameradaki gibidir: optik / hareket bulanıklığı → algılayıcı çözünürlüğü → gürültü → sıkıştırma.
Varsayılan olarak küçük kare olduğu gibi döner (restore=False): sistem gerçek düşük çözünürlüklü kameradaki gibi kareyi
kendi boyutunda işler (aday aşaması küçük kareyi büyütmez); değerlendirme tespit kutularını ilk boyuta ölçekler.
restore=True kareyi ilk boyutuna büyütür (yalnız görselleştirme için; küçük ayrıntılar büyütmeyle geri gelmez ama
aday aşaması daha büyük bir kare görür, sonuç iyimser olur).
"""
import cv2
import numpy as np

KINDS = ("jpeg", "cozunurluk", "bulaniklik", "gurultu", "fps")
PROFILES = {
    "web_kamerasi": {"height": 720, "jpeg": 60, "blur": 5, "noise": 3, "step": 1},
    "guvenlik_kamerasi": {"height": 360, "jpeg": 20, "blur": 7, "noise": 6, "step": 2},
}
JPEG_Q = {1: 40, 2: 20, 3: 10}
HEIGHT = {1: 480, 2: 360, 3: 240}
BLUR_PX = {1: 7, 2: 13, 3: 21}           # 1920 piksel genişliğe göre
NOISE = {1: 4.0, 2: 8.0, 3: 14.0}
STEP = {1: 2, 2: 3, 3: 5}


def params(kind, severity=2):
    if kind in PROFILES:
        return dict(PROFILES[kind])
    if kind not in KINDS:
        raise ValueError(f"bilinmeyen kamera bozulması: {kind} (seçenekler: {', '.join(KINDS + tuple(PROFILES))})")
    s = int(severity)
    p = {"height": None, "jpeg": None, "blur": 0, "noise": 0.0, "step": 1}
    key = {"jpeg": "jpeg", "cozunurluk": "height", "bulaniklik": "blur", "gurultu": "noise", "fps": "step"}[kind]
    p[key] = {"jpeg": JPEG_Q, "height": HEIGHT, "blur": BLUR_PX, "noise": NOISE, "step": STEP}[key][s]
    return p


def motion_kernel(length, angle_deg):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    return k / max(k.sum(), 1e-6)


class CameraSim:
    """Bir video için kamera benzetimi. sim = CameraSim("guvenlik_kamerasi", seed=0); bozuk = sim(kare).

    sim.step > 1 ise çağıran yalnız her step. kareyi işlemelidir (düşük kare hızı); keep(i) bunu söyler."""

    def __init__(self, kind, severity=2, seed=0):
        self.kind, self.sev = kind, severity
        self.p = params(kind, severity)
        self.step = self.p["step"]
        self.rng = np.random.default_rng(seed)
        self.angle = float(self.rng.uniform(0, 180))
        self._kernel = None

    def reset(self):
        self._kernel = None

    def keep(self, i):
        return i % self.step == 0

    def __call__(self, frame, restore=False):
        H, W = frame.shape[:2]
        p, img = self.p, frame
        if p["blur"]:
            if self._kernel is None or self._kernel[0] != W:
                n = max(3, int(round(p["blur"] * W / 1920)) | 1)
                self._kernel = (W, motion_kernel(n, self.angle))
            img = cv2.filter2D(img, -1, self._kernel[1])
        small = img
        if p["height"] and p["height"] < H:
            w = int(round(W * p["height"] / H))
            small = cv2.resize(img, (w, p["height"]), interpolation=cv2.INTER_AREA)
        if p["noise"]:
            cv2.setRNGSeed(int(self.rng.integers(1 << 31)))  # OpenCV'nin hızlı gürültü üreteci, tohumlu
            n = np.empty(small.shape, np.int16)
            cv2.randn(n, (0,) * n.shape[2], (p["noise"],) * n.shape[2])
            small = cv2.add(small.astype(np.int16), n, dtype=cv2.CV_8U)
        if p["jpeg"]:
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(p["jpeg"])])
            small = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if restore and small.shape[:2] != (H, W):
            small = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        return small
