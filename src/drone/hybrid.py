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


class YoloDetector:
    """Ultralytics YOLO11n sarmalayıcısı: yalnız drone sınıfının kutularını (x, y, w, h) ve güvenini döndürür."""

    def __init__(self, weights, conf=0.25, device=None, imgsz=640):
        import os

        import cv2
        os.environ.setdefault("YOLO_AUTOINSTALL", "False")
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
