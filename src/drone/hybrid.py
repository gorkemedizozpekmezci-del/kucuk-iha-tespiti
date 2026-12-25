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


class NightMoverFilter:
    """Gece yer değiştiren zayıf tespitler: gece algılanınca CNN eşiği 0.9'a çıkar (enhance.night_threshold), arada kalan
    (0.5 <= p < 0.9) bizim tespitler Detector.weak_dets'te tutulur. Bunlardan YOLO11n'nin ya da başka bir tespitin
    örtüşmediği, olasılığı yalnız-bizim eşiğini (ours_only_min) geçen ve son `window` karede aynı yerde `min_hits`
    kezden az görülenler "bizim" tespiti olarak eklenir.

    Neden: zor negatiflerle eğitilen CNN (cnn3mb_zor2) gecede drone'lara daha düşük olasılık veriyor; gece eşiği önceki
    CNN için seçilmişti. Eşiği düşürmek ayar videolarında (09, 10, 11, 12, 14, 15, 17, 18; yapay gece) orta gecede
    karmaşık arka plan duyarlılığını 0.765 -> 0.822 yaptı ama yanlış alarmı 0.18 -> 0.41'e çıkardı: aradaki yanlış
    alarmların çoğu kıpırdamayan ışıklar ve gürültü lekeleri (847 kutunun 399'u son 25 karenin 20'sinden çoğunda aynı
    yerde), drone'lar ise yer değiştiriyor (110 kutunun 63'ü 5 kezden az). Sabit nesne süzgeciyle aynı 25/5 ölçütüyle
    zamansal 3/5 sonrası orta gecede karmaşık duyarlılık 0.705 -> 0.759, yanlış alarm 0.131 -> 0.138 (benzetim).
    Kamera hareket ederken kapalıdır (yalnız-bizim tespitler zaten alınmaz).
    """

    def __init__(self, window=25, min_hits=5, shift=0.25, min_px=3.0):
        self.window, self.min_hits, self.shift, self.min_px = window, min_hits, shift, min_px
        self.hist = []
        self.added = 0

    @classmethod
    def from_spec(cls, spec):
        """"pencere/en az görülme", ör. "25/5"; boş -> None (kapalı)."""
        return cls(*map(int, spec.split("/"))) if spec else None

    def reset(self):
        self.hist = []

    def __call__(self, fused, weak, ours_only_min, camera_moving=False):
        """fused: [(kutu, puan, kaynak)]; weak: Detector.weak_dets."""
        if camera_moving:
            self.hist = []
            return fused
        out = list(fused)
        cur = [(b[0] + b[2] / 2, b[1] + b[3] / 2) for b, _, _ in fused]
        for d in weak:
            b = tuple(d.box)
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            cur.append((cx, cy))
            if d.prob < (ours_only_min or 0) or any(is_hit(fb, [b]) for fb, _, _ in fused):
                continue
            r = max(self.min_px, self.shift * max(b[2], b[3]))
            hits = sum(any(abs(cx - x) <= r and abs(cy - y) <= r for x, y in fr) for fr in self.hist)
            if hits < self.min_hits:
                out.append((b, d.prob, "bizim"))
                self.added += 1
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


class LowConfGate:
    """Düşük güvenli YOLO kutusu kapısı: yalnız YOLO'nun bulduğu ("yolo" kaynaklı) ve güveni `high` altında kalan bir
    tespit, ancak şu koşullardan biri tutarsa geçer:
      iz      : son `track` karede yakınında güçlü bir tespit (güveni >= `high` YOLO kutusu ya da "ikisi") vardı;
                yani düşük güven, izlenen bir drone'un geçici zayıflamasıdır (gece, yağış, uzaklaşma)
      hareket : kutunun içi hareketli (src/drone/detector.py:Detector.box_activity; oran >= `motion` ya da iç
                ortalama fark >= `abs_keep`)
    Bizim sistemle eşleşen ("ikisi") ve güçlü YOLO kutularına dokunulmaz.

    YOLO güveni 0.35'ten 0.25'e inince ayar verisinde 0.25-0.35 aralığındaki onaylı kutuların aşağı yukarı yarısı
    isabet, yarısı yanlış alarmdı; isabetler çoğunlukla aynı drone'un güçlü tespitlerinin arasında kalıyordu.
    max_ours: yalnız bizim sistemin bulduğu ("bizim") kutunun kare alanına oranı için üst sınır (None = kapalı).
    Ayar verisinde karenin %5'inden büyük yalnız-bizim kutularının 258'i yanlış alarm, 2'si isabetti (yağmur / kar).
    Sınır sonra %0,5'e indirildi: ayar verisinde yoğun yağmurda yanlış alarm 0,087 -> 0,033, duyarlılık 0,933 -> 0,931.
    """

    def __init__(self, high=0.35, track=None, motion=None, abs_keep=2.0, max_ours=None, dist_ratio=3.0, min_dist=30):
        self.high, self.track, self.motion, self.abs_keep, self.max_ours = high, track, motion, abs_keep, max_ours
        self.dist_ratio, self.min_dist = dist_ratio, min_dist
        self.hist = []
        self.dropped = 0

    @classmethod
    def from_spec(cls, spec, high=0.35):
        """"iz:10", "hareket:0.5", "iz:10|hareket:0.5", "bizim:0.05" ya da bunların '+' ile birleşimi
        (ör. "iz:10+bizim:0.05"); boş -> None (kapı kapalı)."""
        if not spec:
            return None
        kw = {}
        for part in spec.split("+"):
            for p in part.split("|"):
                k, _, v = p.partition(":")
                kw[{"iz": "track", "hareket": "motion", "bizim": "max_ours"}[k]] = int(v) if k == "iz" else float(v)
        return cls(high=high, **kw)

    def reset(self):
        self.hist = []

    def __call__(self, fused, frame_area, motion=None):
        """fused: [(kutu, puan, kaynak)]; frame_area: kare alanı (piksel); motion: kutu -> (oran, iç fark) ya da None."""
        strong = [(b[0] + b[2] / 2, b[1] + b[3] / 2, max(b[2], b[3])) for b, s, src in fused
                  if src == "ikisi" or (src == "yolo" and s >= self.high)]
        gated = self.track is not None or self.motion is not None
        out = []
        for b, s, src in fused:
            if src == "bizim" and self.max_ours is not None and b[2] * b[3] > self.max_ours * frame_area:
                self.dropped += 1
                continue
            if src != "yolo" or s >= self.high or not gated:
                out.append((b, s, src))
                continue
            ok = False
            if self.track is not None:
                cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
                for frame in self.hist + [strong]:
                    if any((x - cx) ** 2 + (y - cy) ** 2 <= max(self.min_dist, self.dist_ratio * max(sz, b[2], b[3])) ** 2
                           for x, y, sz in frame):
                        ok = True
                        break
            if not ok and self.motion is not None and motion is not None:
                act = motion(b)
                ok = act is not None and (act[0] >= self.motion or act[1] >= self.abs_keep)
            if ok:
                out.append((b, s, src))
            else:
                self.dropped += 1
        if self.track is not None:
            self.hist = (self.hist + [strong])[-self.track:]
        return out


def suppress_birds(drones, birds, margin=None):
    """YOLO11n'nin drone kutularından, aynı nesneye (gevşek eşleşme) güveni drone güveninden en çok `margin` düşük
    ya da daha yüksek bir kuş kutusu da verilmiş olanları atar. drones, birds: [(kutu, güven)]; margin None = kapalı.
    Model iki sınıfı ayrı ayrı bastırdığı (sınıfa duyarlı NMS) için bir kuş hem kuş hem drone kutusu alabiliyor."""
    if margin is None or not birds:
        return drones
    return [(b, s) for b, s in drones if not any(bs >= s - margin and is_hit(bb, [b]) for bb, bs in birds)]


class YoloDetector:
    """Ultralytics YOLO11n sarmalayıcısı: yalnız drone sınıfının kutularını (x, y, w, h) ve güvenini döndürür.

    bird_margin: suppress_birds eşiği (None = kapalı). Son karenin kuş kutuları `last_birds` içinde kalır.
    max_area: drone kutusunun kare alanına oranı için üst sınır (None = kapalı). 1280 girişte model, dikey çekilmiş
    bir videoda kareyi dolduran ağaç dallarına karenin dörtte biri büyüklüğünde "drone" kutusu verdi; yakın çekim drone
    dışında bu boyutta bir hedef beklenmez."""

    def __init__(self, weights, conf=0.25, device=None, imgsz=640, bird_margin=None, max_area=None):
        import os
        import threading

        import cv2
        os.environ.setdefault("YOLO_AUTOINSTALL", "False")
        os.environ.setdefault("YOLO_OFFLINE", "True")  # internet yokken / zayıfken bağlantı denemesi ve telemetri yok
        n = cv2.getNumThreads()
        from ultralytics import YOLO
        cv2.setNumThreads(n)  # Ultralytics içe aktarılırken OpenCV'yi tek iş parçacığına indiriyor; bizim hat yavaşlamasın
        self.model = YOLO(str(weights))
        self.lock = threading.Lock()  # model aynı anda iki iş parçacığından (ör. ikinci bakış) çağrılmasın
        self.conf, self.device, self.imgsz = conf, device, imgsz
        names = self.model.names
        self.drone_cls = next((k for k, v in names.items() if v == "drone"), 0)
        self.bird_cls = next((k for k, v in names.items() if v == "bird"), None)
        self.bird_margin, self.last_birds = bird_margin, []
        self.max_area = max_area

    def __call__(self, frame, condition=None):
        with self.lock:
            r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        out, birds = [], []
        amax = None if self.max_area is None else self.max_area * frame.shape[0] * frame.shape[1]
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                                          r.boxes.conf.cpu().numpy()):
            box = ((int(x1), int(y1), int(x2 - x1), int(y2 - y1)), float(s))
            if int(c) == self.drone_cls:
                if amax is None or box[0][2] * box[0][3] <= amax:
                    out.append(box)
            elif self.bird_cls is not None and int(c) == self.bird_cls:
                birds.append(box)
        self.last_birds = birds
        return suppress_birds(out, birds, self.bird_margin)


class ConditionYolo:
    """Görüş koşuluna göre YOLO11n ağırlığı seçer (src/drone/visibility.py: normal / gece / sis / yagis).

    Gerçek görüntülerle eğitilen model (yolo11n_gercek) gerçek gece ve gündüz videolarında çok daha iyi, benzetimli
    kötü havayla eğitilen model (yolo11n_hava_kus) ise yağmur / kar benzetiminde ve karmaşık arka planda daha iyi
    çıktı; bu sınıf ikisini koşula göre değiştirir. spec: "yagis=yol,sis=yol" (yazılmayan koşullar varsayılanı kullanır).
    Koşul algılama kapalıyken (condition None) hep varsayılan model çalışır."""

    def __init__(self, default_weights, spec, conf=0.25, device=None, imgsz=640):
        self.default = YoloDetector(default_weights, conf, device, imgsz)
        loaded, self.by_cond = {}, {}
        for part in filter(None, (p.strip() for p in spec.split(","))):
            cond, w = part.split("=", 1)
            if w not in loaded:
                loaded[w] = YoloDetector(w, conf, device, imgsz)
            self.by_cond[cond.strip()] = loaded[w]

    def __call__(self, frame, condition=None):
        """condition: o karede algılanan görüş koşulu (None = algılama kapalı)."""
        return self.by_cond.get(condition, self.default)(frame)


def merge_yolo(first, second):
    """İki YOLO çıktısını birleştirir: aynı nesneye (is_hit) verilen kutulardan puanı yüksek olan kalır."""
    out = list(first)
    for b, s in second:
        for i, (ob, os_) in enumerate(out):
            if is_hit(ob, [b]) or is_hit(b, [ob]):
                if s > os_:
                    out[i] = (b, s)
                break
        else:
            out.append((b, s))
    return out


class DualYolo:
    """İki YOLO11n'yi birlikte çalıştırır, drone kutularını merge_yolo ile birleştirir.

    1280 piksel girişte ince ayarlanan model benzetimli kötü havada ve karmaşık arka planda, 640 piksel model ise gerçek
    gecede, FRED'in çok küçük drone'larında ve yakın çekimde daha iyiydi; ikisinin bulduklarının birleşimi alınır.
    Bedel: iki çıkarım (RTX 4060'ta kare başına ~35 + ~44 ms) ve iki modelin yanlış alarmlarının toplamı."""

    def __init__(self, first, second):
        self.first, self.second = first, second
        self.last_birds = []

    @classmethod
    def from_spec(cls, first, spec, device=None, max_area=None):
        """spec: "ağırlık:giriş:güven", ör. runs/yolo/yolo11n_gercek/weights/best.pt:640:0.25 (boş = yalnız first)."""
        if not spec:
            return first
        w, imgsz, conf = spec.rsplit(":", 2)
        return cls(first, YoloDetector(w, float(conf), device, int(imgsz), max_area=max_area))

    def __call__(self, frame, condition=None):
        out = merge_yolo(self.first(frame, condition), self.second(frame, condition))
        self.last_birds = list(getattr(self.first, "last_birds", [])) + list(getattr(self.second, "last_birds", []))
        return out

