"""Yapay hava koşulları: yağmur, kar, sis, gece (düşük ışık). Kötü hava dayanıklılık testi ve veri artırma için.

Elimizdeki drone videolarının hepsi gündüz, açık / bulutlu havada çekildi. Bu modül aynı videolara kontrollü,
yeniden üretilebilir (tohumlu) hava etkileri ekler; böylece aynı kare ve aynı yer gerçeğiyle "hava kötüleşince
sistem ne kadar bozuluyor" ölçülebilir. Yapay hava gerçek havanın yerini tutmaz: sonuçlar bir alt sınır / eğilim
olarak yorumlanmalıdır.

Modeller (şiddet 1 = hafif, 2 = orta, 3 = yoğun):
  sis   : atmosferik saçılma modeli I = J·t + A·(1 − t), t = exp(−β·d). Derinlik d görüntünün üstünde (gökyüzü,
          uzak) büyük, altında küçük kabul edilir. A = açık gri hava ışığı.
  gece  : karartma (gama + kazanç), sensör gürültüsü (Gauss), hafif bulanıklık. Alacakaranlık / zayıf aydınlatma
          benzetimidir; tam karanlıkta görünür ışık kamerası zaten hiçbir şey görmez (termal kamera gerekir).
  yağmur: her karede yeni, eğik, hareket bulanıklığına uğramış açık renkli çizgiler + hafif kontrast kaybı.
  kar   : kareler arasında kalıcı, aşağı doğru düşen ve yana savrulan tanecikler (farklı boyut / hız: yakın
          tanecikler büyük ve hızlı) + yoğun karda hafif pus.
Yağış katmanı her zaman 1920 piksel genişlikte çizilip kare boyutuna ölçeklenir: aynı şiddet her çözünürlükte görüntünün
aynı oranını kaplar (önceden 720p kare 1080p'nin yaklaşık üçte biri kadar yağmur alıyordu). 1920 genişlikte sonuç değişmez.
"""
import cv2
import numpy as np

KINDS = ("sis", "gece", "yagmur", "kar")
REF_W = 1920                                        # yağış katmanının çizildiği genişlik

FOG_T = {1: 0.65, 2: 0.45, 3: 0.28}                 # gökyüzündeki geçirgenlik t
NIGHT = {1: (0.45, 1.4, 4.0), 2: (0.28, 1.8, 7.0), 3: (0.16, 2.2, 10.0)}  # kazanç, gama, gürültü std
RAIN_PER_MPX = {1: 120, 2: 300, 3: 650}             # megapiksel başına yağmur çizgisi (1920 genişlikte)
SNOW_PER_MPX = {1: 250, 2: 700, 3: 1600}            # megapiksel başına kar tanesi (1920 genişlikte)


class WeatherSim:
    """Bir video için hava benzetimi; kar gibi kalıcı durumlar kareler arasında korunur.

    sim = WeatherSim("kar", 2, seed=0); bozuk = sim(kare)
    """

    def __init__(self, kind, severity=2, seed=0):
        if kind not in KINDS:
            raise ValueError(f"bilinmeyen hava: {kind} (seçenekler: {', '.join(KINDS)})")
        self.kind, self.sev = kind, int(severity)
        self.rng = np.random.default_rng(seed)
        self.shape = None
        self.flakes = None

    def reset(self):
        self.shape = self.flakes = None

    def __call__(self, frame):
        H, W = frame.shape[:2]
        if self.shape != (H, W):
            self.shape = (H, W)
            self.flakes = None
        return getattr(self, "_" + self.kind)(frame)

    # ---------------------------------------------------------------- sis
    def _sis(self, frame):
        H, W = frame.shape[:2]
        t_sky = FOG_T[self.sev]
        beta = -np.log(t_sky)
        # derinlik: üst kenarda 1 (gökyüzü, uzak), alt kenarda 0,35 (yakın zemin)
        d = np.linspace(1.0, 0.35, H, dtype=np.float32)[:, None]
        t = np.ascontiguousarray(np.broadcast_to(np.exp(-beta * d), (H, W)), dtype=np.float32)
        return cv2.blendLinear(frame, np.full_like(frame, 215), t, 1 - t)

    # ---------------------------------------------------------------- gece
    def _gece(self, frame):
        gain, gamma, noise = NIGHT[self.sev]
        lut = np.clip(255 * gain * (np.arange(256) / 255.0) ** gamma, 0, 255).astype(np.uint8)
        x = cv2.GaussianBlur(cv2.LUT(frame, lut), (3, 3), 0)
        cv2.setRNGSeed(int(self.rng.integers(1 << 31)))  # OpenCV'nin hızlı gürültü üreteci, tohumlu
        g = np.empty(x.shape[:2], np.int16)
        cv2.randn(g, 0, noise)                               # gri (parlaklık) sensör gürültüsü
        c = np.empty(x.shape, np.int16)
        cv2.randn(c, 0, 0.4 * noise)                         # renk gürültüsü
        n = cv2.add(cv2.merge([g, g, g]), c)
        return cv2.add(x.astype(np.int16), n, dtype=cv2.CV_8U)

    # ---------------------------------------------------------------- yağmur
    @staticmethod
    def _ref_shape(frame):
        H, W = frame.shape[:2]
        return int(round(H * REF_W / W)), REF_W

    @staticmethod
    def _finish_layer(layer, frame):
        """Yumuşat ve kare boyutuna getir."""
        layer = cv2.GaussianBlur(layer, (3, 3), 0)
        H, W = frame.shape[:2]
        if layer.shape != (H, W):
            layer = cv2.resize(layer, (W, H), interpolation=cv2.INTER_AREA if W < REF_W else cv2.INTER_LINEAR)
        return layer

    def _yagmur(self, frame):
        H, W = self._ref_shape(frame)
        n = int(RAIN_PER_MPX[self.sev] * H * W / 1e6)
        layer = np.zeros((H, W), np.float32)
        ang = np.deg2rad(self.rng.uniform(8, 18))  # bu kare için rüzgâr açısı
        L = self.rng.uniform(25, 60, n)
        x0 = self.rng.uniform(-0.1 * W, W, n)
        y0 = self.rng.uniform(-0.1 * H, H, n)
        x1, y1 = x0 + L * np.sin(ang), y0 + L * np.cos(ang)
        val = self.rng.uniform(0.35, 0.8, n)
        for a, b, c, d, v in zip(x0, y0, x1, y1, val):
            cv2.line(layer, (int(a), int(b)), (int(c), int(d)), float(v), 2, cv2.LINE_AA)
        layer = self._finish_layer(layer, frame)
        base = cv2.convertScaleAbs(frame, alpha=0.85, beta=18)  # yağmurda kontrast ve parlaklık düşer
        return cv2.blendLinear(base, np.full_like(frame, 235), 1 - layer, layer)

    # ---------------------------------------------------------------- kar
    def _init_flakes(self, H, W):
        n = int(SNOW_PER_MPX[self.sev] * H * W / 1e6)
        z = self.rng.uniform(0, 1, n) ** 2           # 0 = uzak (küçük, yavaş), 1 = yakın (büyük, hızlı)
        self.flakes = {
            "x": self.rng.uniform(0, W, n), "y": self.rng.uniform(0, H, n),
            "r": 1.0 + 3.5 * z,
            "vy": (2.0 + 9.0 * z) * self.rng.uniform(0.8, 1.2, n),
            "vx": self.rng.normal(0, 1.0, n),
            "ph": self.rng.uniform(0, 2 * np.pi, n),
            "a": 0.55 + 0.4 * z,
        }

    def _kar(self, frame):
        H, W = self._ref_shape(frame)
        if self.flakes is None:
            self._init_flakes(H, W)
        f = self.flakes
        f["ph"] += 0.15
        f["x"] = (f["x"] + f["vx"] + 1.5 * np.sin(f["ph"])) % W
        f["y"] = f["y"] + f["vy"]
        out_of = f["y"] > H + 10
        f["y"][out_of] = self.rng.uniform(-20, 0, out_of.sum())
        f["x"][out_of] = self.rng.uniform(0, W, out_of.sum())
        layer = np.zeros((H, W), np.float32)
        for x, y, r, a in zip(f["x"], f["y"], f["r"], f["a"]):
            cv2.circle(layer, (int(x), int(y)), max(1, int(round(r))), float(a), -1, cv2.LINE_AA)
        layer = self._finish_layer(layer, frame)
        base = frame
        if self.sev >= 2:  # yoğun karda hafif pus
            k = 0.12 if self.sev == 2 else 0.25
            base = cv2.convertScaleAbs(frame, alpha=1 - k, beta=220 * k)
        return cv2.blendLinear(base, np.full_like(frame, 245), 1 - layer, layer)


def apply_random(img, rng, p=0.5):
    """Veri artırma için: olasılık p ile rastgele bir hava ve şiddet uygula (tek görüntü, durum tutmaz)."""
    if rng.random() >= p:
        return img
    kind = KINDS[rng.integers(len(KINDS))]
    sim = WeatherSim(kind, int(rng.integers(1, 4)), seed=int(rng.integers(1 << 31)))
    if kind == "kar":  # tek görüntüde taneciklerin dağılımı ilk karede de rastgele
        sim(img)
    return sim(img)


def augment_crop(img, rng, center_flake=False):
    """CNN veri artırma: 64x64 kırpıntıya rastgele hava (sis / gece / yağmur / kar), kırpıntı ölçeğinde.

    img: HxWx3 uint8. center_flake=True (arka plan kırpıntıları için) ise yağış seçildiğinde merkeze de bir kar
    tanesi / yağmur çizgisi konur: kötü havada aday üretici tam olarak bu tür kırpıntılar üretir ve CNN'in bunlara
    "arka plan" demesi gerekir.
    """
    H, W = img.shape[:2]
    kind = KINDS[rng.integers(len(KINDS))]
    x = img.astype(np.float32)
    if kind == "sis":
        t, A = rng.uniform(0.3, 0.9), rng.uniform(180, 235)
        x = x * t + A * (1 - t)
    elif kind == "gece":
        gain, gamma, noise = rng.uniform(0.15, 0.6), rng.uniform(1.2, 2.2), rng.uniform(2, 10)
        x = 255 * gain * (x / 255) ** gamma
        x = cv2.GaussianBlur(x, (3, 3), 0)
        x = x + rng.normal(0, noise, (H, W, 1)) + rng.normal(0, 0.4 * noise, (H, W, 3))
    else:
        layer = np.zeros((H, W), np.float32)
        if kind == "yagmur":
            x = x * 0.85 + 18
            ang = np.deg2rad(rng.uniform(5, 20))
            segs = [(rng.uniform(-8, W), rng.uniform(-8, H), rng.uniform(8, 30)) for _ in range(rng.integers(1, 9))]
            if center_flake:
                segs.append((W / 2 - 2, H / 2 - 8, rng.uniform(10, 20)))
            for a, b, L in segs:
                cv2.line(layer, (int(a), int(b)), (int(a + L * np.sin(ang)), int(b + L * np.cos(ang))),
                         float(rng.uniform(0.3, 0.8)), 1, cv2.LINE_AA)
            top = 235
        else:  # kar
            if rng.random() < 0.4:
                k = rng.uniform(0.05, 0.25)
                x = x * (1 - k) + 220 * k
            pts = [(rng.uniform(0, W), rng.uniform(0, H)) for _ in range(rng.integers(1, 11))]
            if center_flake:
                pts.append((W / 2 + rng.uniform(-3, 3), H / 2 + rng.uniform(-3, 3)))
            for px, py in pts:
                r = rng.uniform(0.7, 2.8)
                cv2.circle(layer, (int(px * 16), int(py * 16)), int(r * 16), float(rng.uniform(0.55, 0.95)), -1,
                           cv2.LINE_AA, shift=4)
            top = 245
        layer = cv2.GaussianBlur(layer, (3, 3), 0)[..., None]
        x = x * (1 - layer) + top * layer
    return np.clip(x, 0, 255).astype(np.uint8)
