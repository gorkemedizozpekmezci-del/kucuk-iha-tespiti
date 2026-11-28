"""DUT Anti-UAV veri seti okuyucuları. Kutular her zaman (x, y, w, h) piksel."""
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DUT_DIR = ROOT / "data" / "raw" / "dut"


def read_voc(xml_path):
    """Pascal VOC XML -> [(x, y, w, h), ...]"""
    boxes = []
    for obj in ET.parse(xml_path).getroot().iter("object"):
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (int(float(bb.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


def dut_detection(split="test", root=DUT_DIR):
    """(görüntü yolu, kutular) çiftleri. split: train | val | test"""
    d = Path(root) / "detection" / split
    for xml in sorted((d / "xml").glob("*.xml")):
        img = d / "img" / (xml.stem + ".jpg")
        if img.exists():
            yield img, read_voc(xml)


FBD_DIR = ROOT / "data" / "raw" / "fbd_sv" / "FBD-SV-2024"


def fbd_videos(split="train", root=FBD_DIR):
    """FBD-SV-2024 video adları (ör. bird_100). split: train | val"""
    return sorted(p.stem for p in (Path(root) / "videos" / split).glob("*.mp4"))


_FBD_INDEX = {}


def _fbd_index(split, root):
    """Etiket klasörünü bir kez listeleyip video -> xml dosyaları sözlüğü kur (her video için glob yavaş)."""
    key = (str(root), split)
    if key not in _FBD_INDEX:
        import os

        d = Path(root) / "labels" / split
        idx = {}
        for name in os.listdir(d):
            if name.endswith(".xml"):
                idx.setdefault(name.rsplit("_", 1)[0], []).append(d / name)
        _FBD_INDEX[key] = idx
    return _FBD_INDEX[key]


def fbd_video_labels(video, split="train", root=FBD_DIR):
    """{kare indeksi: [(x, y, w, h), ...]}. Etiket dosyası olmayan kare bu sözlükte yer almaz."""
    return {int(x.stem.rsplit("_", 1)[1]): read_voc(x) for x in sorted(_fbd_index(split, root).get(video, []))}


def fbd_frames(video, split="train", root=FBD_DIR, step=1):
    """(kare indeksi, BGR kare, kuş kutuları) üçlüleri; her `step` karede bir."""
    import cv2

    labels = fbd_video_labels(video, split, root)
    cap = cv2.VideoCapture(str(Path(root) / "videos" / split / f"{video}.mp4"))
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i, frame, labels.get(i, [])
        i += 1
    cap.release()


def dut_tracking_videos(root=DUT_DIR):
    return sorted(p.name for p in (Path(root) / "tracking" / "Anti-UAV-Tracking-V0").glob("video*") if p.is_dir())


def dut_tracking(video, root=DUT_DIR):
    """Bir takip videosu için (kare yolu, kutular) çiftleri.

    GT dosyasında her kare için bir satır "x y w h" bulunur; drone görünmüyorsa
    genişlik/yükseklik 0 olabilir, bu durumda kutu listesi boş döner.
    """
    root = Path(root) / "tracking"
    frames = sorted((root / "Anti-UAV-Tracking-V0" / video).glob("*.jpg"))
    lines = (root / "Anti-UAV-Tracking-V0GT" / f"{video}_gt.txt").read_text().split("\n")
    lines = [ln.replace(",", " ").split() for ln in lines if ln.strip()]
    for i, f in enumerate(frames):
        boxes = []
        if i < len(lines) and len(lines[i]) >= 4:
            x, y, w, h = (int(float(v)) for v in lines[i][:4])
            if w > 0 and h > 0:
                boxes.append((x, y, w, h))
        yield f, boxes
