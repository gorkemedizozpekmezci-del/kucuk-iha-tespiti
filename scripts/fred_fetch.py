"""FRED (Florence RGB-Event Drone) verisinden yalnız RGB karelerini ve etiketlerini indirir.

Her dizi Hugging Face'te tek bir zip (~0.45 GB); çoğu olay kamerası (event) verisi. Zip'in içindekiler
HTTP aralık (Range) isteğiyle okunur, böylece yalnız istenen dosyalar iner.

  list   : bir dizinin zip içeriğini yazar
  probe  : her diziden birkaç RGB kare alıp parlaklığını ölçer (gece dizilerini bulmak için)
  fetch  : seçilen dizilerin RGB karelerini (adım ile seyreltilmiş) ve etiket dosyalarını indirir

Kaynak: https://huggingface.co/datasets/GabrieleMagrini/FRED (Apache-2.0)
"""
import argparse
import io
import json
import posixpath
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://huggingface.co/datasets/GabrieleMagrini/FRED/resolve/main"
IMG_EXT = (".jpg", ".jpeg", ".png")


class HttpRangeFile(io.RawIOBase):
    """Uzak dosyayı aralık istekleriyle okunabilen, konumlanabilen bir dosya gibi gösterir."""

    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block, self.cache = url, 0, block, {}
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Length"])
        self.fetched = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _get(self, a, b):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b - 1}"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        self.fetched += len(data)
        return data

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        out = bytearray()
        while n > 0:
            bi = self.pos // self.block
            if bi not in self.cache:
                if len(self.cache) > 64:
                    self.cache.clear()
                a = bi * self.block
                self.cache[bi] = self._get(a, min(a + self.block, self.size))
            blk = self.cache[bi]
            o = self.pos - bi * self.block
            take = blk[o:o + n]
            out += take
            self.pos += len(take)
            n -= len(take)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def open_seq(split, seq):
    f = HttpRangeFile(f"{BASE}/{split}/{seq}.zip")
    return f, zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))


def rgb_names(z):
    names = [n for n in z.namelist() if n.lower().endswith(IMG_EXT) and "rgb" in n.lower()]
    return sorted(names)


def safe_target(root, name):
    p = posixpath.normpath(name)
    if p.startswith("/") or p.startswith("..") or ":" in p:
        raise ValueError(f"güvensiz yol: {name}")
    return root / p


def cmd_list(a):
    f, z = open_seq(a.split, a.seq)
    infos = z.infolist()
    dirs = {}
    for i in infos:
        d = posixpath.dirname(i.filename)
        c = dirs.setdefault(d, [0, 0])
        c[0] += 1
        c[1] += i.file_size
    for d, (n, s) in sorted(dirs.items()):
        print(f"{d or '.'}: {n} dosya, {s / 1e6:.1f} MB")
    for i in infos:
        if not i.filename.lower().endswith(IMG_EXT) and not i.is_dir():
            print("  ", i.filename, i.file_size)
    print(f"okunan {f.fetched / 1e6:.2f} MB / zip {f.size / 1e6:.0f} MB")


def cmd_probe(a):
    import cv2
    import numpy as np
    out = open(a.out, "a", encoding="utf-8")
    for split in ("train", "test"):
        lst = json.loads(urllib.request.urlopen(
            f"https://huggingface.co/api/datasets/GabrieleMagrini/FRED/tree/main/{split}").read())
        for e in sorted(lst, key=lambda e: int(Path(e["path"]).stem)):
            seq = Path(e["path"]).stem
            try:
                f, z = open_seq(split, seq)
                names = rgb_names(z)
                vals = []
                for k in range(a.n):
                    nm = names[len(names) * (2 * k + 1) // (2 * a.n)]
                    img = cv2.imdecode(np.frombuffer(z.read(nm), np.uint8), cv2.IMREAD_GRAYSCALE)
                    vals.append(float(img.mean()))
                    if a.thumbs and k == a.n // 2:
                        col = cv2.imdecode(np.frombuffer(z.read(nm), np.uint8), cv2.IMREAD_COLOR)
                        Path(a.thumbs).mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(f"{a.thumbs}/{split}_{seq}.jpg", cv2.resize(col, (320, 180)))
                rec = dict(split=split, seq=seq, n_rgb=len(names), mean=vals,
                           shape=list(img.shape), zip_mb=round(f.size / 1e6))
            except Exception as ex:  # noqa: BLE001
                rec = dict(split=split, seq=seq, error=str(ex))
            print(json.dumps(rec), file=out, flush=True)
            print(rec.get("seq"), rec.get("mean", rec.get("error")), flush=True)


def read_member(url, info):
    """Tek bir zip üyesini, yerel başlığı ile birlikte tek aralık isteğiyle okur."""
    import struct
    import zlib
    a = info.header_offset
    b = a + 30 + len(info.filename.encode()) + 1024 + info.compress_size
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        buf = r.read()
    if buf[:4] != b"PK\x03\x04":
        raise ValueError("yerel başlık bulunamadı")
    n, m = struct.unpack("<HH", buf[26:30])
    data = buf[30 + n + m:30 + n + m + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        return data, len(buf)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(data, -15), len(buf)
    raise ValueError(f"desteklenmeyen sıkıştırma {info.compress_type}")


def cmd_fetch(a):
    from concurrent.futures import ThreadPoolExecutor
    root = Path(a.root)

    def one(item):
        split, seq = item.split("/")
        dest = root / split / seq
        if (dest / ".tamam").exists():
            return None
        url = f"{BASE}/{split}/{seq}.zip"
        f, z = open_seq(split, seq)
        names = rgb_names(z)
        keep = names[::a.step] + [n for n in z.namelist() if n.lower().endswith(".txt")]
        total = f.fetched
        for n in keep:
            data, got = read_member(url, z.getinfo(n))
            total += got
            t = safe_target(dest, n)
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_bytes(data)
        (dest / ".tamam").write_text(f"{len(names[::a.step])} kare, {total / 1e6:.1f} MB\n")
        return f"{item} {len(names[::a.step])} kare {total / 1e6:.1f} MB"

    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(one, a.seqs):
            if msg:
                print(msg, flush=True)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    l = sp.add_parser("list"); l.add_argument("split"); l.add_argument("seq")
    pr = sp.add_parser("probe"); pr.add_argument("--n", type=int, default=3); pr.add_argument("--out", required=True); pr.add_argument("--thumbs", default="")
    fe = sp.add_parser("fetch"); fe.add_argument("--root", default="data/raw/fred")
    fe.add_argument("--step", type=int, default=10); fe.add_argument("--workers", type=int, default=6)
    fe.add_argument("seqs", nargs="+")
    a = p.parse_args()
    {"list": cmd_list, "probe": cmd_probe, "fetch": cmd_fetch}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
