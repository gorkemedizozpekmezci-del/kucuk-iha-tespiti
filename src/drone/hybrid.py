"""Melez sistem: klasik aday + hafif CNN (bizim) ile YOLO11n'nin tespitlerini birleştirir.

Ölçümler iki sistemin birbirini tamamladığını gösterdi: YOLO11n tek karede, gecede ve karda güçlü; bizim sistem kare
farkını kullandığı için sabit kamerada ve bina / ağaç önünde YOLO11n'nin kaçırdığı hareketli drone'ları buluyor.

Birleştirme (kare başına, zamansal doğrulamadan önce):
  - iki sistemin aynı drone'a verdiği tespitler (gevşek eşleşme kuralı: IoU > 0,1 ya da merkez içeride ve boyut oranı
    ≤ 4) tek tespit olur; kutu YOLO11n'ninki (daha isabetli), puan ikisinin büyüğü, kaynak "ikisi"
  - yalnız birinin bulduğu tespit olduğu gibi eklenir (kaynak "bizim" ya da "yolo")
Puanlar farklı ölçeklerde (CNN olasılığı / YOLO güveni); birleştirmede yalnız kutular ve kaynak kullanılır.
"""
from .evaluate import is_hit


def ours_only_threshold(ours_only_min, camera_moving):
    """Kamera hareket ederken (src/drone/camera_motion.py) bizim sistemin kare farkı ayırt ediciliğini yitirir; yalnız
    bizim bulduğumuz tespitler alınmaz, YOLO11n'ye güvenilir (DUT hareketli kamera videolarında melez yanlış alarmının
    çoğu bunlardı). Kamera hareketi algılama kapalıysa camera_moving hep False'tur."""
    return float("inf") if camera_moving else ours_only_min


def fuse(ours, yolo, ours_only_min=None):
    """ours, yolo: [(kutu, puan)] -> [(kutu, puan, kaynak)].

    ours_only_min: yalnız bizim sistemin bulduğu (YOLO11n'nin doğrulamadığı) tespitler için en düşük CNN olasılığı;
    melezin yanlış alarmının çoğu bu tespitlerden gelir. None = hepsi alınır."""
    out = [(tuple(b), s, "yolo") for b, s in yolo]
    for b, s in ours:
        for i, (yb, ys, src) in enumerate(out):
            if src == "yolo" and is_hit(yb, [b]):
                out[i] = (yb, max(ys, s), "ikisi")
                break
        else:
            if ours_only_min is None or s >= ours_only_min:
                out.append((tuple(b), s, "bizim"))
    return out


class StaticFilter:
    """Sabit nesne bastırma: yalnız YOLO11n'nin bulduğu (bizim sistemin doğrulamadığı) ve son `window` karede en az
    `min_hits` kez aynı yerde görülen tespitler düşürülür.

    Test videolarında YOLO11n'nin yanlış alarmlarının çoğu hiç kıpırdamayan nesnelerdeydi (görüntü kenarındaki bir
    direk, lamba, tabela, projektör). Uçan drone yer değiştirir; aynı noktada duruyorsa da pervaneleri ve titreşimi kare
    farkı bırakır. Bu yüzden kutunun içindeki hareket oranı (src/drone/detector.py:motion_ratio) `motion_keep` ve üstündeyse
    tespit sabit sayılmaz. Bizim sistemle eşleşen tespitler ("ikisi") zaten hareket koşulundan geçtiği için dokunulmaz.
    Kamera hareket ederken her şey yer değiştirir, ayrıca kare farkı anlamsızdır: filtre devre dışı kalır, geçmiş silinir.
    Oran tek başına yetmiyor: yağmurda çizgiler kutunun çevresindeki halkayı da hareketli gösterir, yavaş drone'un oranı
    0.75'in altına iner (video13 yağmur-3'te duyarlılık 0.59 -> 0.50). Bu yüzden kutu içindeki ortalama mutlak kare farkı
    `abs_keep` ve üstündeyse de tespit sabit sayılmaz. Test videolarında düşürülen 100 sabit nesne kutusunun iç farkı en
    çok 1.07, yağmurda düşürülen drone kutularınınki en az 3.3 idi; eşik 2.0 aradadır. (Yağış algılanınca süzgeci
    kapatmak işe yaramadı: bu karelerin çoğunda görüş koşulu "normal" çıkıyordu.)
    """

    def __init__(self, window=25, min_hits=15, shift=0.25, min_px=3.0, motion_keep=0.75, abs_keep=2.0):
        self.window, self.min_hits, self.shift, self.min_px, self.motion_keep = window, min_hits, shift, min_px, motion_keep
        self.abs_keep = abs_keep
        self.hist = []
        self.dropped = 0

    @classmethod
    def from_spec(cls, spec):
        """"pencere/en az görülme", ör. "25/5"; boş -> None (süzgeç kapalı)."""
        return cls(*map(int, spec.split("/"))) if spec else None

    def reset(self):
        self.hist = []

    def __call__(self, fused, camera_moving=False, motion=None):
        """fused: fuse() çıktısı [(kutu, puan, kaynak)]; motion: kutu -> (hareket oranı, iç ortalama fark) ya da None
        (src/drone/detector.py:Detector.box_activity)."""
        if camera_moving:
            self.hist = []
            return fused
        cur, out = [], []
        for b, s, src in fused:
            if src != "yolo":
                out.append((b, s, src))
                continue
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            cur.append((cx, cy))
            r = max(self.min_px, self.shift * max(b[2], b[3]))
            hits = sum(any(abs(cx - x) <= r and abs(cy - y) <= r for x, y in fr) for fr in self.hist)
            m = motion(b) if motion is not None else None
            moving = m is not None and (m[0] >= self.motion_keep or m[1] >= self.abs_keep)
            if hits >= self.min_hits and not moving:
                self.dropped += 1
                continue
            out.append((b, s, src))
        self.hist = (self.hist + [cur])[-self.window:]
        return out


class FlockFilter:
    """Sürü kuralı: bir karede çok sayıda drone benzeri nesne varsa sahne kuş sürüsü sayılır ve yalnız bizim sistemin
    bulduğu (YOLO11n'nin doğrulamadığı) tespitler düşürülür; YOLO'nun ve ikisinin bulduğu tespitlere dokunulmaz.

    Kuş sürüsü test videolarında melezin onaylı yanlış alarmlarının %88'i yalnız-bizim tespitlerdi. CNN sürüdeki kuşları
    çoğunlukla "kuş" değil "drone" sanıyor (kuş sanılan aday sayısı ayırt etmiyor); ama aynı anda pek çoğunu buluyor.
    Ayar verisinde (eğitim kuş videoları, testte kullanılmayan DUT takip videoları) gerçek drone'un yalnız-bizim
    tespitinin olduğu karelerde hareket koşulundan geçen tespit sayısı en çok 2, kuş yanlış alarmlarında ortanca 14 idi.

    count: "det" = hareket koşulundan geçen bizim tespit sayısı, "aday" = drone olasılığı >= 0.5 aday sayısı (hareket
    koşulundan önce); son `window` karenin ortancası `min_count` ile karşılaştırılır.
    Bilinen sınır: birlikte uçan birden çok drone (drone sürüsü) bu kuralla yalnız YOLO'ya kalır; veri setlerinde
    neredeyse hep tek drone olduğu için bu durum ölçülemedi.
    """

    def __init__(self, count="det", min_count=4, window=1):
        self.count, self.min_count, self.window = count, min_count, window
        self.hist = []
        self.dropped = 0

    @classmethod
    def from_spec(cls, spec):
        """"det:4" ya da "aday:5/5" (sayım:en az[/pencere]); boş -> None (kural kapalı)."""
        if not spec:
            return None
        count, _, rest = spec.partition(":")
        k, _, w = rest.partition("/")
        return cls(count, int(k), int(w or 1))

    def reset(self):
        self.hist = []

    def __call__(self, fused, timings):
        """timings: Detector.timings (n_det, n_drone)."""
        n = timings.get("n_det" if self.count == "det" else "n_drone", 0)
        self.hist = (self.hist + [n])[-self.window:]
        if sorted(self.hist)[len(self.hist) // 2] < self.min_count:
            return fused
        out = [f for f in fused if f[2] != "bizim"]
        self.dropped += len(fused) - len(out)
        return out


class YoloDetector:
    """Ultralytics YOLO11n sarmalayıcısı: yalnız drone sınıfının kutularını (x, y, w, h) ve güvenini döndürür."""

    def __init__(self, weights, conf=0.25, device=None, imgsz=640):
        import os

        import cv2
        os.environ.setdefault("YOLO_AUTOINSTALL", "False")
        os.environ.setdefault("YOLO_OFFLINE", "True")  # internet yokken / zayıfken bağlantı denemesi ve telemetri yok
        n = cv2.getNumThreads()
        from ultralytics import YOLO
        cv2.setNumThreads(n)  # Ultralytics içe aktarılırken OpenCV'yi tek iş parçacığına indiriyor; bizim hat yavaşlamasın
        self.model = YOLO(str(weights))
        self.conf, self.device, self.imgsz = conf, device, imgsz
        names = self.model.names
        self.drone_cls = next((k for k, v in names.items() if v == "drone"), 0)

    def __call__(self, frame):
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        out = []
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                          r.boxes.conf.cpu().numpy()):
            if int(c) == self.drone_cls:
                out.append(((int(x1), int(y1), int(x2 - x1), int(y2 - y1)), float(s)))
        return out
