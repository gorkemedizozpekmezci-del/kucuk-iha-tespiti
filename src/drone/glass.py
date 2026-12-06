"""Cam arkasından çekim benzetimi: toz / leke, cam üstünde yağmur damlası, buğu, iç mekân yansıması.

Kamera bir odanın içinden pencere camının arkasından dışarıyı izliyorsa, gökyüzündeki küçük drone ile kamera
arasında bir cam yüzeyi daha olur. Camın üstündeki her şey odak dışıdır (kamera uzağa odaklı), kareler arasında
yerinde durur ya da yavaşça kayar. Asıl tehlike şu: camdaki küçük, koyu, yuvarlak bir leke gökyüzünde uzak bir
drone'a çok benzer. Telefonla kirli camın arkasından çekilen gerçek kayıtta (data/raw/negatif/dis_1.mp4) hem
bizim sistem hem YOLO11n bu lekelere alarm verdi.

Modeller (şiddet 1 = hafif, 2 = orta, 3 = yoğun; boyutlar 1920 px genişliğe göre verilip ölçeklenir):
  toz    : camda sabit, odak dışı (bulanık kenarlı) koyu / açık lekeler; kareler arasında hiç kıpırdamaz.
  damla  : camdaki yağmur damlaları. Her damla küçük bir mercektir: arkasındaki sahnenin bulanık, ters dönmüş
           görüntüsünü gösterir, kenarı koyu bir halkadır. Damlaların bir kısmı yavaşça aşağı kayar.
  bugu   : yoğuşma. Kontrast düşer, beyaz bir perde iner, görüntü bulanıklaşır. Buğu her yerde eşit değildir
           (silinmiş / kurumuş daha açık alanlar olur).
  yansima: odanın camdaki silik yansıması: sabit, düşük frekanslı açık-koyu bölgeler ve birkaç parlak lamba
           lekesi, sahneye saydam olarak eklenir.

Yapay cam etkisi gerçeğin yerini tutmaz; sonuçlar bir eğilim olarak yorumlanmalıdır.

    sim = GlassSim("damla", 2, seed=0); bozuk = sim(kare)
"""
import cv2
import numpy as np

KINDS = ("toz", "damla", "bugu", "yansima")

DUST_N = {1: 12, 2: 35, 3: 80}            # leke sayısı (1920 px genişlikte)
DUST_R = (2.0, 14.0)                      # leke yarıçapı aralığı, px
DROP_N = {1: 25, 2: 70, 3: 160}           # damla sayısı
DROP_R = (4.0, 28.0)                      # damla yarıçapı aralığı, px
DROP_SLIDE = {1: 0.10, 2: 0.20, 3: 0.30}  # kayan damla oranı
FOG = {1: (0.25, 3), 2: (0.45, 7), 3: (0.65, 13)}   # buğu: beyaz perde oranı, bulanıklık çekirdeği
REFL = {1: 0.12, 2: 0.22, 3: 0.35}        # yansıma saydamlığı


class GlassSim:
    """Bir video için cam benzetimi; lekeler, damlalar ve yansıma kareler arasında korunur."""

    def __init__(self, kind, severity=2, seed=0):
        if kind not in KINDS:
            raise ValueError(f"bilinmeyen cam etkisi: {kind} (seçenekler: {', '.join(KINDS)})")
        self.kind, self.sev = kind, int(severity)
        self.seed = seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.shape = None
        self.state = None

    def __call__(self, frame):
        H, W = frame.shape[:2]
        if self.shape != (H, W):
            self.shape = (H, W)
            self.state = getattr(self, "_init_" + self.kind)(H, W)
        return getattr(self, "_" + self.kind)(frame)

    # ---------------------------------------------------------------- toz
    def _init_toz(self, H, W):
        s = W / 1920
        n = max(1, int(round(DUST_N[self.sev] * W * H / (1920 * 1080))))
        mask = np.zeros((H, W), np.float32)  # >0 koyu, <0 açık leke
        for _ in range(n):
            r = self.rng.uniform(*DUST_R) * s
            x, y = self.rng.uniform(0, W), self.rng.uniform(0, H)
            v = self.rng.uniform(0.35, 0.8) * (1 if self.rng.random() < 0.8 else -0.6)
            cv2.circle(mask, (int(x), int(y)), max(1, int(round(r))), v, -1, cv2.LINE_AA)
        k = int(max(3, round(5 * s))) | 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)  # odak dışı: kenarlar yumuşak
        ys, xs = np.nonzero(np.abs(mask) > 1e-3)
        box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) if len(ys) else (0, 1, 0, 1)
        m = mask[box[0]:box[1], box[2]:box[3], None]
        return box, np.maximum(m, 0), np.maximum(-m, 0)

    def _toz(self, frame):
        (y0, y1, x0, x1), dark, light = self.state
        out = frame.copy()
        f = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = np.clip(f * (1 - dark) + (255 - f) * light, 0, 255).astype(np.uint8)
        return out

    # ---------------------------------------------------------------- damla
    def _init_damla(self, H, W):
        s = W / 1920
        n = max(1, int(round(DROP_N[self.sev] * W * H / (1920 * 1080))))
        drops = []
        for _ in range(n):
            r = float(np.clip(self.rng.lognormal(np.log(9), 0.5), *DROP_R)) * s
            slide = self.rng.random() < DROP_SLIDE[self.sev]
            drops.append({"x": self.rng.uniform(0, W), "y": self.rng.uniform(0, H), "r": max(2.0, r),
                          "vy": self.rng.uniform(1.5, 6.0) * s if slide else 0.0,
                          "e": self.rng.uniform(1.0, 1.35)})  # dikey uzama
        return drops

    def _damla(self, frame):
        H, W = frame.shape[:2]
        k = int(max(5, round(15 * W / 1920))) | 1
        blur = cv2.GaussianBlur(frame, (k, k), 0)  # damlanın gösterdiği sahne odak dışıdır
        out = frame.copy()
        for d in self.state:
            if d["vy"]:
                d["y"] += d["vy"]
                if d["y"] - d["r"] * d["e"] > H:  # alttan çıkan damla üstten yeniden başlar
                    d["y"], d["x"] = -d["r"] * d["e"], self.rng.uniform(0, W)
            self._draw_drop(out, blur, d)
        return out

    @staticmethod
    def _draw_drop(out, blur, d):
        H, W = out.shape[:2]
        rx, ry = d["r"], d["r"] * d["e"]
        x0, x1 = int(max(0, d["x"] - rx - 1)), int(min(W, d["x"] + rx + 2))
        y0, y1 = int(max(0, d["y"] - ry - 1)), int(min(H, d["y"] + ry + 2))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        u, v = (xx - d["x"]) / rx, (yy - d["y"]) / ry
        rho = np.sqrt(u * u + v * v)
        inside = rho < 1
        if not inside.any():
            return
        # mercek: damla, arkasındaki daha geniş bir alanın ters dönmüş görüntüsünü gösterir
        mag = 2.5
        sx = np.clip(d["x"] - u * rx * mag, 0, W - 1).astype(np.float32)
        sy = np.clip(d["y"] - v * ry * mag, 0, H - 1).astype(np.float32)
        lens = cv2.remap(blur, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        lens = lens * 0.85 + 30  # damla biraz açık ve düşük kontrastlı görünür
        rim = np.clip((rho - 0.75) / 0.25, 0, 1)[..., None]  # kenara doğru koyulaşan halka
        lens = lens * (1 - 0.55 * rim)
        a = np.clip((1 - rho) / 0.12, 0, 1)[..., None]       # yumuşak kenar
        patch = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = np.clip(patch * (1 - a) + lens * a, 0, 255).astype(np.uint8)

    # ---------------------------------------------------------------- buğu
    def _init_bugu(self, H, W):
        # düzgün olmayan buğu: düşük frekanslı gürültü, 0,5–1 arasında
        small = self.rng.random((max(2, H // 120), max(2, W // 120))).astype(np.float32)
        m = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
        m = cv2.GaussianBlur(m, (0, 0), W / 40)
        m = (m - m.min()) / (np.ptp(m) + 1e-6)
        return (0.5 + 0.5 * m)[..., None]

    def _bugu(self, frame):
        veil, k = FOG[self.sev]
        k = int(max(3, round(k * frame.shape[1] / 1920))) | 1
        b = cv2.GaussianBlur(frame, (k, k), 0).astype(np.float32)
        a = veil * self.state
        return np.clip(b * (1 - a) + 235 * a, 0, 255).astype(np.uint8)

    # ---------------------------------------------------------------- yansıma
    def _init_yansima(self, H, W):
        small = self.rng.random((6, 10)).astype(np.float32)
        r = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
        r = cv2.GaussianBlur(r, (0, 0), W / 25)
        r = (r - r.min()) / (np.ptp(r) + 1e-6) * 180
        s = W / 1920
        for _ in range(int(self.rng.integers(2, 5))):  # lamba / ekran gibi parlak lekeler
            c = (int(self.rng.uniform(0, W)), int(self.rng.uniform(0, H)))
            cv2.circle(r, c, int(self.rng.uniform(15, 60) * s), 255, -1, cv2.LINE_AA)
        r = cv2.GaussianBlur(r, (0, 0), 6 * s)
        return np.repeat(r[..., None], 3, axis=2)

    def _yansima(self, frame):
        a = REFL[self.sev]
        f = frame.astype(np.float32)
        return np.clip(f + a * self.state * (1 - f / 255), 0, 255).astype(np.uint8)  # ekran karışımına yakın
