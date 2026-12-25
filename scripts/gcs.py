"""Yer kontrol istasyonu (YKİ) görünümlü izleme arayüzü (sunum demosu).

Tespit hattı demo.py ile aynıdır (klasik aday üretimi + hafif CNN + hareket koşulu + zamansal doğrulama 3/5).
Üstüne şunlar eklenir:
  - iz takibi (src/drone/tracking.py): onaylanan tespitlere kalıcı numara (HEDEF-1, HEDEF-2, ...), Kalman filtresiyle
    kaçırılan karelerde konum tahmini, hız / yön ve 1 sn'lik tahmini rota, iz kuyruğu, izlenme süresi
  - durum paneli: TEMİZ / DOĞRULANIYOR / UYARI (aktif onaylı hedef varken yanıp söner)
  - hedef görüntüsü: en güvenilir hedefin büyütülmüş kırpıntısı ve bilgileri
  - iz tablosu, sistem paneli (FPS, aşama süreleri, aday sayısı), zaman damgalı olay günlüğü
  - isteğe bağlı kayıt: işaretli video ve olay günlüğü outputs/gcs/ altına yazılır

Konumlar görüntü pikseli cinsindendir. --hfov (kameranın yatay görüş açısı, derece) verilirse kamera eksenine göre
yaklaşık açısal sapma (azimut / yükseliş) da gösterilir; mesafe ve coğrafi konum hesaplanmaz.

Tuşlar: boşluk duraklat, o video aç, r baştan, p ara çıktılar, f tam ekran, q / Esc çık.

Örnekler:
  python scripts/gcs.py
  python scripts/gcs.py --input video.mp4
  python scripts/gcs.py --camera 0 --hfov 62
"""
import argparse
import datetime
import math
import sys
import time
import tkinter as tk
from collections import deque
from concurrent.futures import wait
from pathlib import Path
from tkinter import filedialog, simpledialog, ttk
from types import SimpleNamespace

import cv2
import numpy as np
import yaml
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from demo import IMG_EXT, VID_EXT, Source, is_stream, side_panels  # noqa: E402
from drone.detector import Detector  # noqa: E402
from drone.parallel import pool  # noqa: E402
from drone.temporal import TemporalFilter  # noqa: E402
from drone.tracking import ACTIVE_WITHIN, Tracker, center  # noqa: E402
from drone.visibility import LABELS, Visibility  # noqa: E402
from drone.camera import CameraSim  # noqa: E402
from drone.weather import WeatherSim  # noqa: E402

OUT = ROOT / "outputs" / "gcs"
C = {"bg": "#0e1318", "panel": "#151c23", "line": "#25303a", "text": "#d8dee5", "muted": "#7f8c98",
     "green": "#2fb36b", "amber": "#e8a317", "red": "#e5484d", "red_dim": "#7a2427", "accent": "#4cc2ff"}
# OpenCV (BGR) karşılıkları
BGR = {"red": (77, 72, 229), "amber": (23, 163, 232), "cand": (140, 140, 140), "bird": (230, 170, 60),
       "reticle": (170, 170, 170), "red_dim": (39, 36, 122)}
VIS_MODES = {"Otomatik": "auto", "Kapalı": None, "Gece": "gece", "Sis": "sis", "Yağış": "yagis"}
SIM_CHOICES = {"Yok": None, "Sis (orta)": ("sis", 2), "Sis (yoğun)": ("sis", 3),
               "Gece (orta)": ("gece", 2), "Gece (yoğun)": ("gece", 3),
               "Yağmur (orta)": ("yagmur", 2), "Yağmur (yoğun)": ("yagmur", 3),
               "Kar (orta)": ("kar", 2), "Kar (yoğun)": ("kar", 3),
               "Web kamerası": ("web_kamerasi", 0), "Güvenlik kamerası": ("guvenlik_kamerasi", 0)}
SRC_NAMES = {"yakin": "yakından ikinci bakış", "bizim": "bizim sistem", "yolo": "YOLO11n", "ikisi": "ikisi de"}
VIS_FIX = {"gece": "yalnız bilgi", "sis": "yalnız bilgi", "yagis": "zamansal minimum"}  # bkz. configs/default.yaml enhance
SHOW_LOST_AFTER = 3  # tek tük kaçırılan kareler etiketi oynatmasın


def fmt_t(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def brackets(img, box, color, t=2):
    """Köşe parantezli hedef çerçevesi."""
    x, y, w, h = (int(round(v)) for v in box)
    pad = 4
    x0, y0, x1, y1 = x - pad, y - pad, x + w + pad, y + h + pad
    L = max(6, int(0.35 * min(x1 - x0, y1 - y0)))
    for (px, py, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(img, (px, py), (px + dx * L, py), color, t, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * L), color, t, cv2.LINE_AA)


def tag(img, text, org, color, scale=0.48):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(max(org[1], th + 6))
    cv2.rectangle(img, (x - 2, y - th - 5), (x + tw + 3, y + 3), (20, 20, 20), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


class GCS:
    def __init__(self, root, args):
        self.root, self.args = root, args
        cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
        cv2.setNumThreads(args.threads)
        self.motion_value = args.motion_min if args.motion_min >= 0 else 0.75
        self.det = Detector(cfg, args.run, "opencv", "cpu", args.threads, args.threshold, 0.5,
                            self.motion_value if args.motion_min >= 0 else None)
        self.enh_cfg = dict(cfg.get("enhance", {}))
        self.sim = None  # yapay hava (sunum / test için)
        self.yolo = None  # melez mod: bizim sistem + YOLO11n (src/drone/hybrid.py)
        self.static = None  # melez: yalnız YOLO'nun bulduğu sabit nesneleri bastıran süzgeç
        self.flock = None  # melez: karede çok aday varsa (kuş sürüsü) yalnız bizim bulduğu tespitleri düşürür
        self.night = None  # melez: gecede eşik altında kalan ama yer değiştiren bizim tespitleri ekler
        self.gate = None  # melez: düşük güven kapısı (ör. yalnız bizim bulduğu çok büyük kutuları atar)
        self.look = None  # melez: izlenen hedef kaybolunca yakından ikinci bakış (src/drone/second_look.py)
        if args.hybrid:
            from drone.hybrid import FlockFilter, LowConfGate, NightMoverFilter, StaticFilter, YoloDetector
            self.yolo = YoloDetector(args.hybrid, conf=args.yolo_conf, imgsz=args.yolo_imgsz, max_area=args.max_area if args.max_area > 0 else None)
            self.static = StaticFilter.from_spec(args.static_filter)
            self.flock = FlockFilter.from_spec(args.flock)
            self.night = NightMoverFilter.from_spec(args.night_mover)
            self.gate = LowConfGate.from_spec(args.gate)
            from drone.second_look import SecondLook, yolo_look
            self.look = SecondLook.from_spec(args.second_look, yolo_look(self.yolo))
        classes = self.det.clf.classes
        self.bird_idx = classes.index("bird") if "bird" in classes else None
        k, n = (int(x) for x in args.temporal.split("/"))
        self.tf, self.tracker = TemporalFilter(n, k), Tracker(kalman=not args.no_kalman)
        self.source = self.it = self.job = self.writer = None
        self.due = 0.0  # sıradaki karenin oynatma zamanı (schedule_next)
        self.ticks = deque(maxlen=30)  # ekrana basılan karelerin zamanı (gerçek kare hızı)
        self.ahead = None  # arka planda hazırlanan sonraki kare (yalnız video dosyası)
        self.kind = self.value = None
        self.paused, self.frame_idx, self.n_read, self.times = False, 0, 0, deque(maxlen=30)
        self.last_frame, self.log_file, self.blink = None, None, False
        self._photo = self._target_photo = None
        self.build_ui()
        self.box = self.video_box()
        self.show_placeholder("Kaynak secin:  Video ac (O)  ya da  Kamera")
        self.log(f"Sistem hazır. Model: {Path(args.run).name} (0,59 MB), CPU, "
                 f"{args.threads} iş parçacığı, eşik {args.threshold:.2f}"
                 + (f" | melez: YOLO11n {Path(args.hybrid).parent.parent.name}, giriş {args.yolo_imgsz} px, "
                    f"güven ≥ {args.yolo_conf:.2f}" + (f", kapı {args.gate}" if args.gate else "")
                    + (f", ikinci bakış {args.second_look}" if args.second_look else "") if args.hybrid else "")
                 + f" | onay {args.temporal}", "accent")
        self.center_window()
        self.tick()

    # ---------- arayüz ----------
    def build_ui(self):
        r = self.root
        r.title("Küçük İHA Tespit Sistemi - Yer Kontrol İstasyonu")
        r.configure(bg=C["bg"])
        st = ttk.Style(r)
        st.theme_use("clam")
        st.configure(".", background=C["panel"], foreground=C["text"], fieldbackground=C["panel"],
                     bordercolor=C["line"], font=("Segoe UI", 10))
        st.configure("TButton", background="#1f2a34", foreground=C["text"], padding=(10, 5), borderwidth=1)
        st.map("TButton", background=[("active", "#2a3946")])
        st.configure("TCheckbutton", background=C["bg"], foreground=C["text"])
        st.map("TCheckbutton", background=[("active", C["bg"])])
        # salt okunur açılır menü: clam teması kutuyu açık gri yapıyor, açık renkli yazı okunmuyordu
        st.configure("TCombobox", foreground=C["text"], background="#1f2a34", arrowcolor=C["text"])
        st.map("TCombobox", fieldbackground=[("readonly", "#1f2a34")], foreground=[("readonly", C["text"])],
               selectbackground=[("readonly", "#1f2a34")], selectforeground=[("readonly", C["text"])],
               background=[("active", "#2a3946")])
        for opt, col in (("background", "#1f2a34"), ("foreground", C["text"]), ("selectBackground", "#2a3946"),
                         ("selectForeground", C["text"])):
            r.option_add(f"*TCombobox*Listbox.{opt}", col)
        st.configure("Horizontal.TScale", background=C["bg"], troughcolor=C["line"])
        st.configure("Treeview", background=C["panel"], fieldbackground=C["panel"], foreground=C["text"],
                     rowheight=22, borderwidth=0)
        st.configure("Treeview.Heading", background="#1f2a34", foreground=C["muted"], relief="flat",
                     font=("Segoe UI", 9, "bold"))
        st.map("Treeview", background=[("selected", "#2a3946")])

        top = self.top = tk.Frame(r, bg=C["bg"])
        top.pack(fill="x", padx=12, pady=(10, 6))
        tk.Label(top, text="KÜÇÜK İHA TESPİT SİSTEMİ", bg=C["bg"], fg=C["text"],
                 font=("Segoe UI", 15, "bold")).pack(side="left")
        tk.Label(top, text="  yer kontrol istasyonu  |  elektro-optik kanal", bg=C["bg"], fg=C["muted"],
                 font=("Segoe UI", 10)).pack(side="left", pady=(5, 0))
        self.clock = tk.Label(top, bg=C["bg"], fg=C["text"], font=("Consolas", 13, "bold"))
        self.clock.pack(side="right")
        self.state_lbl = tk.Label(top, text="BEKLEMEDE", bg=C["line"], fg=C["text"], padx=10,
                                  font=("Segoe UI", 9, "bold"))
        self.state_lbl.pack(side="right", padx=12)

        body = tk.Frame(r, bg=C["bg"])
        body.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        left = tk.Frame(body, bg=C["bg"])
        left.pack(side="left", fill="both", expand=True)
        right = self.right = tk.Frame(body, bg=C["bg"])
        right.pack(side="right", fill="y", padx=(12, 0))

        self.video = tk.Label(left, bg="black", bd=0)
        self.video.pack(anchor="nw")
        bar = self.bar = tk.Frame(left, bg=C["bg"])
        bar.pack(fill="x", pady=(8, 0))
        ttk.Button(bar, text="Video aç (O)", command=self.open_file).pack(side="left")
        ttk.Button(bar, text="Kamera", command=self.open_camera).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="IP kamera", command=self.open_stream).pack(side="left", padx=(6, 0))
        self.pause_btn = ttk.Button(bar, text="Duraklat (Boşluk)", command=self.toggle_pause)
        self.pause_btn.pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Baştan (R)", command=self.restart).pack(side="left", padx=(6, 0))
        self.v_cands = tk.BooleanVar(value=False)  # tarama ayrıntısı (aday / doğrulanan kutular); varsayılan kapalı
        self.v_panels = tk.BooleanVar(value=False)
        self.v_motion = tk.BooleanVar(value=self.args.motion_min >= 0)
        self.v_record = tk.BooleanVar(value=False)
        self.v_sound = tk.BooleanVar(value=False)
        for text, var, cmd in (("Taramayı göster", self.v_cands, None), ("Ara çıktılar (P)", self.v_panels, None),
                               ("Hareket koşulu", self.v_motion, self.on_motion),
                               ("Kayıt", self.v_record, self.on_record), ("Sesli uyarı", self.v_sound, None)):
            ttk.Checkbutton(bar, text=text, variable=var, command=cmd).pack(side="left", padx=(12, 0))
        thr = self.thr = tk.Frame(left, bg=C["bg"])
        thr.pack(fill="x", pady=(6, 0))
        tk.Label(thr, text="CNN eşiği", bg=C["bg"], fg=C["muted"]).pack(side="left")
        self.v_thr = tk.DoubleVar(value=self.args.threshold)
        ttk.Scale(thr, from_=0.3, to=0.95, variable=self.v_thr, length=220,
                  command=self.on_threshold).pack(side="left", padx=8)
        self.thr_lbl = tk.Label(thr, text=f"{self.args.threshold:.2f}", bg=C["bg"], fg=C["text"], width=5)
        self.thr_lbl.pack(side="left")
        tk.Label(thr, text="Görüş modu", bg=C["bg"], fg=C["muted"]).pack(side="left", padx=(18, 6))
        start = "Otomatik" if self.enh_cfg.get("enabled") else "Kapalı"
        self.v_vis = tk.StringVar(value=start)
        cb = ttk.Combobox(thr, textvariable=self.v_vis, values=list(VIS_MODES), width=10, state="readonly")
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: (self.on_vis_mode(), self.root.focus_set()))
        tk.Label(thr, text="Yapay hava / kamera (test)", bg=C["bg"], fg=C["muted"]).pack(side="left", padx=(18, 6))
        self.v_sim = tk.StringVar(value="Yok")
        cb2 = ttk.Combobox(thr, textvariable=self.v_sim, values=list(SIM_CHOICES), width=17, state="readonly")
        cb2.pack(side="left")
        cb2.bind("<<ComboboxSelected>>", lambda e: (self.on_sim(), self.root.focus_set()))
        tk.Label(thr, text="kırmızı: onaylı İHA   (taramada gri: aday, sarı: doğrulanıyor)", bg=C["bg"],
                 fg=C["muted"]).pack(side="right")

        def section(title):
            f = tk.Frame(right, bg=C["panel"], highlightthickness=1, highlightbackground=C["line"])
            f.pack(fill="x", pady=(0, 8))
            tk.Label(f, text=title, bg=C["panel"], fg=C["muted"], font=("Segoe UI", 9, "bold"),
                     anchor="w").pack(fill="x", padx=10, pady=(6, 2))
            return f

        s = section("DURUM")
        self.alarm = tk.Label(s, text="BEKLEMEDE", bg=C["line"], fg="white", font=("Segoe UI", 17, "bold"),
                              pady=8)
        self.alarm.pack(fill="x", padx=10)
        self.alarm_sub = tk.Label(s, text="kaynak seçilmedi", bg=C["panel"], fg=C["muted"], wraplength=400)
        self.alarm_sub.pack(fill="x", padx=10, pady=(4, 8))

        s = section("HEDEF GÖRÜNTÜSÜ")
        row = tk.Frame(s, bg=C["panel"])
        row.pack(fill="x", padx=10, pady=(0, 8))
        self._blank = ImageTk.PhotoImage(Image.new("RGB", (150, 150), (0, 0, 0)))
        self.target_img = tk.Label(row, bg="black", image=self._blank, bd=0)
        self.target_img.pack(side="left")
        self.target_txt = tk.Label(row, text="hedef yok", bg=C["panel"], fg=C["text"], justify="left",
                                   anchor="nw", font=("Consolas", 9), width=36, height=12)
        self.target_txt.pack(side="left", fill="both", expand=True, padx=(10, 0))

        s = section("İZLER")
        cols = ("iz", "durum", "konum", "hiz", "guven", "sure")
        self.table = ttk.Treeview(s, columns=cols, show="headings", height=5)
        for c, t, w in zip(cols, ("İz", "Durum", "Konum (px)" if not self.args.hfov else "Az / El (°)",
                                  "Hız / yön", "Güven", "Süre"), (74, 84, 90, 100, 46, 46)):
            self.table.heading(c, text=t)
            self.table.column(c, width=w, anchor="w")
        self.table.tag_configure("onay", foreground=C["red"])
        self.table.tag_configure("dogrula", foreground=C["amber"])
        self.table.tag_configure("kayip", foreground=C["muted"])
        self.table.tag_configure("tahmin", foreground=C["amber"])
        self.table.pack(fill="x", padx=10, pady=(0, 8))

        s = section("SİSTEM")
        grid = tk.Frame(s, bg=C["panel"])
        grid.pack(fill="x", padx=10, pady=(0, 8))
        self.sys = {}
        for i, k in enumerate(("Kaynak", "Mod", "Çözünürlük", "Hız", "Görüş", "Kamera", "Aday / kare",
                               "Aday aşaması", "Kırpma + CNN", "Kayıt")):
            tk.Label(grid, text=k, bg=C["panel"], fg=C["muted"], anchor="w").grid(row=i, column=0, sticky="w")
            v = tk.Label(grid, text="-", bg=C["panel"], fg=C["text"], anchor="w", font=("Consolas", 10))
            v.grid(row=i, column=1, sticky="w", padx=(12, 0))
            self.sys[k] = v

        s = section("OLAY GÜNLÜĞÜ")
        self.logbox = tk.Text(s, height=6, width=58, bg="#0b1014", fg=C["text"], bd=0, font=("Consolas", 9),
                              wrap="word", insertbackground=C["text"])
        self.logbox.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        for name in ("red", "amber", "green", "accent", "muted"):
            self.logbox.tag_configure(name, foreground=C[name])
        self.logbox.configure(state="disabled")
        # uzun değerler (ör. melez modun süzgeç listesi) sağ sütunu genişletip pencereyi ekrandan taşırmasın
        r.update_idletasks()
        names_w = max(w.winfo_reqwidth() for w in grid.grid_slaves(column=0))
        for v in self.sys.values():
            v.configure(wraplength=right.winfo_reqwidth() - names_w - 40, justify="left")

        r.bind("<space>", lambda e: self.toggle_pause())
        r.bind("o", lambda e: self.open_file())
        r.bind("r", lambda e: self.restart())
        r.bind("p", lambda e: self.v_panels.set(not self.v_panels.get()))
        r.bind("f", lambda e: r.attributes("-fullscreen", not r.attributes("-fullscreen")))
        r.bind("q", lambda e: self.quit())
        r.bind("<Escape>", lambda e: self.quit())
        r.protocol("WM_DELETE_WINDOW", self.quit)

    def video_box(self):
        """Video alanının en büyük boyutu: ekrana sığacak şekilde, sağ sütun ve denetimler düşülerek."""
        if self.args.width:
            return self.args.width, 10 ** 6
        r = self.root
        r.update_idletasks()
        sw, sh = r.winfo_screenwidth(), r.winfo_screenheight()
        chrome = self.top.winfo_reqheight() + self.bar.winfo_reqheight() + self.thr.winfo_reqheight()
        avail_w = sw - self.right.winfo_reqwidth() - 60
        avail_h = sh - chrome - 140  # pencere başlığı, görev çubuğu, kenar boşlukları
        w = int(min(avail_w, avail_h * 16 / 9))
        return max(640, w), max(360, avail_h)

    def center_window(self):
        r = self.root
        r.update_idletasks()
        x = max(0, (r.winfo_screenwidth() - r.winfo_reqwidth()) // 2)
        r.geometry(f"+{x}+0")

    # ---------- olaylar ----------
    def log(self, text, color=None, t_video=None):
        now = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"{now}" + (f" [{fmt_t(t_video)}]" if t_video is not None else "") + f"  {text}\n"
        self.logbox.configure(state="normal")
        self.logbox.insert("end", line, color or ())
        self.logbox.see("end")
        self.logbox.configure(state="disabled")
        if self.log_file is None:
            OUT.mkdir(parents=True, exist_ok=True)
            self.log_file = open(OUT / f"olay_gunlugu_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt", "a",
                                 encoding="utf-8")
        self.log_file.write(line)
        self.log_file.flush()

    def on_threshold(self, _=None):
        v = round(self.v_thr.get(), 2)
        self.det.threshold = v
        self.thr_lbl.configure(text=f"{v:.2f}")

    def on_motion(self):
        self.det.motion_min = self.motion_value if self.v_motion.get() else None
        self.log(f"Hareket koşulu {'açık' if self.v_motion.get() else 'kapalı'}", "muted")

    def on_sim(self):
        choice = SIM_CHOICES[self.v_sim.get()]
        was_cam = isinstance(self.sim, CameraSim)
        if was_cam or (choice and choice[0] in ("web_kamerasi", "guvenlik_kamerasi")):
            # kamera profili kareyi küçültür (sistem küçük kareyi işler): boyut değişince önceki kare ve izler geçersiz
            self.det.reset()
            self.tf.reset()
            self.tracker.reset()
            if self.static is not None:
                self.static.reset()
            if self.gate is not None:
                self.gate.reset()
            if self.look is not None:
                self.look.reset()
            if self.flock is not None:
                self.flock.reset()
            if self.night is not None:
                self.night.reset()
        if choice is None:
            self.sim = None
        elif choice[0] in ("web_kamerasi", "guvenlik_kamerasi"):  # düşük kaliteli kamera (src/drone/camera.py)
            self.sim = CameraSim(*choice, seed=0)
        else:
            self.sim = WeatherSim(*choice, seed=0)
        self.log(f"Yapay hava / kamera: {self.v_sim.get()}" + (" (görüntüye benzetim ekleniyor, gerçek değil)"
                                                      if choice else ""), "accent")

    def on_vis_mode(self):
        """Görüş modu: Otomatik (her karede tahmin), Kapalı ya da operatörün seçtiği koşul."""
        mode = VIS_MODES[self.v_vis.get()]
        gen = self.det.gen
        if mode is None:
            gen.vis, gen.condition = None, "normal"
        elif gen.vis is None:
            gen.vis = Visibility({**self.enh_cfg, "mode": mode})
        else:
            gen.vis.cfg = {**gen.vis.cfg, "mode": mode}
            gen.vis.hist = []
        self.log(f"Görüş modu: {self.v_vis.get()}", "accent")

    def on_record(self):
        if self.v_record.get():
            self.log("Kayıt başladı", "accent")
        else:
            self.stop_writer()

    def stop_writer(self):
        if self.writer is not None:
            self.writer[0].release()
            self.log(f"Kayıt durdu: {self.writer[2]}", "accent")
            self.writer = None

    def open_file(self):
        pat = " ".join(f"*{e}" for e in sorted(VID_EXT | IMG_EXT))
        init = (str(Path(self.value).parent) if self.kind == "input" and not is_stream(self.value)
                else str(Path.home() / "Desktop"))
        path = filedialog.askopenfilename(parent=self.root, title="Video ya da görüntü seçin", initialdir=init,
                                          filetypes=[("Video / görüntü", pat), ("Tüm dosyalar", "*.*")])
        if path:
            self.start("input", path)

    def open_stream(self):
        """IP / güvenlik kamerası: RTSP ya da HTTP akış adresi (kullanıcı adı / şifre adreste olabilir, gösterilmez)."""
        url = simpledialog.askstring(
            "IP kamera", "Akış adresi (ör. rtsp://kullanici:sifre@192.168.1.10:554/stream1):",
            parent=self.root, initialvalue=getattr(self, "_last_url", "rtsp://"))
        self.root.focus_set()
        if url and is_stream(url.strip()):
            self._last_url = url.strip()
            self.log("Akışa bağlanılıyor...", "muted")
            self.root.update_idletasks()
            self.start("input", self._last_url)

    def open_camera(self):
        self.start("camera", self.args.camera if self.args.camera is not None else 0)

    def restart(self):
        if self.kind is not None:
            self.start(self.kind, self.value)

    def toggle_pause(self):
        if self.it is None:
            return
        self.paused = not self.paused
        self.pause_btn.configure(text="Sürdür (Boşluk)" if self.paused else "Duraklat (Boşluk)")
        self.log("Duraklatıldı" if self.paused else "Sürdürüldü", "muted")
        self.ticks.clear()
        if not self.paused:
            self.schedule(1)

    def start(self, kind, value):
        self.close_source()
        try:
            src = Source(SimpleNamespace(max_frames=0, fps=25), kind, value)
        except SystemExit as e:
            self.log(f"Açılamadı: {e}", "red")
            return
        if kind == "camera" and not src.cap.isOpened():
            self.log(f"Kamera {value} açılamadı", "red")
            return
        self.stop_writer()
        self.source, self.kind, self.value = src, kind, value
        self.it = iter(src)
        self.det.reset()
        self.tf.reset()
        self.tracker.reset()
        if self.static is not None:
            self.static.reset()
        if self.gate is not None:
            self.gate.reset()
        if self.look is not None:
            self.look.reset()
        if self.flock is not None:
            self.flock.reset()
        if self.night is not None:
            self.night.reset()
        self.frame_idx, self.n_read, self.paused = 0, 0, False
        if self.sim is not None:
            self.sim.reset()
        self.times.clear()
        self.ticks.clear()
        self.due = 0.0
        self.pause_btn.configure(text="Duraklat (Boşluk)")
        self.sys["Kaynak"].configure(text=src.name[:34])
        self.log(f"Kaynak açıldı: {src.name} ({src.fps:.0f} kare/sn)", "accent")
        self.schedule(1)

    def close_source(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None
        if self.ahead is not None:  # okuma sürerken kaynak kapatılmasın
            wait([self.ahead])
            self.ahead = None
        if self.source is not None:
            self.source.close()
        self.source = self.it = None

    def eff_fps(self):
        """İşlenen karelerin hızı: düşük kare hızı benzetiminde (kamera profili) kaynak hızının 1 / step'i."""
        step = getattr(self.sim, "step", 1) if self.sim is not None else 1
        return self.source.fps / step

    def schedule(self, ms):
        if self.job is not None:
            self.root.after_cancel(self.job)
        self.job = self.root.after(ms, self.step)

    def quit(self):
        self.close_source()
        self.stop_writer()
        if self.log_file:
            self.log_file.close()
        self.root.destroy()

    # ---------- işleme ----------
    def _read(self, n, sim):
        """n. kareyi oku, gerekiyorsa benzetimi uygula -> (kare, uygulanan benzetim, atlanacak mı)."""
        frame, _, _ = next(self.it)
        if sim is None:
            return frame, None, False
        if not getattr(sim, "keep", lambda i: True)(n):
            return frame, sim, True
        return sim(frame), sim, False

    def _read_ahead(self, n, sim):
        """_read + kareler arası durum tutmayan işler (ekran boyutuna küçültme, YOLO): önceki kare işlenirken yapılır."""
        frame, sim, skip = self._read(n, sim)
        if skip:
            return frame, sim, skip, None, None
        view = self.fit(frame)
        return frame, sim, skip, view, self.yolo(frame) if self.yolo is not None else None

    def next_frame(self):
        """Sıradaki kare -> (kare, benzetim, atlanacak mı, ekran görüntüsü, YOLO sonucu); son ikisi None olabilir. Video dosyasında bir sonraki kare,
        bu kare işlenirken arka planda hazırlanır; canlı kaynakta önceden okunmaz (en yeni kare istenir).
        Kaynak bitince StopIteration."""
        live = self.source is not None and self.source.kind in ("camera", "stream")
        job, self.ahead = self.ahead, None
        item = job.result() if job is not None else (*self._read(self.n_read + 1, self.sim), None, None)
        self.n_read += 1
        if not live:
            self.ahead = pool().submit(self._read_ahead, self.n_read + 1, self.sim)
        return item

    def step(self):
        self.job = None
        if self.it is None or self.paused:
            return
        t_start = time.perf_counter()
        try:
            frame, sim, skip, view, ydets = self.next_frame()
        except StopIteration:
            self.it = None
            if self.source is not None and self.source.kind in ("camera", "stream"):
                self.log("Bağlantı kesildi (R: yeniden bağlan)", "red")
            else:
                self.log("Kaynak sona erdi (R: baştan, O: başka video)", "muted")
            self.update_status()
            return
        if skip or sim is not self.sim:  # düşük kare hızı benzetimi ya da benzetim yeni değişti: bu kare atlanır
            self.schedule_next(t_start)
            return
        self.process(frame, sim_done=True, view=view, ydets=ydets)
        self.schedule_next(t_start)

    def schedule_next(self, t_start):
        """Kaynağın hızında oynat: sıradaki karenin zamanı bir kare süresi ileri alınır; geride kalınca en çok 0,2 sn'lik
        gecikme beklemeden kapatılır (kareler atlanmaz, işlem yetişmezse video yavaş oynar)."""
        self.due = max(self.due, t_start - 0.2) + 1 / self.source.fps
        self.schedule(max(1, int(1000 * (self.due - time.perf_counter()))))

    def process(self, frame, sim_done=False, view=None, ydets=None):
        if self.sim is not None and not sim_done:
            frame = self.sim(frame)
        prev = self.det.gen.prev_gray
        t0 = time.perf_counter()
        # YOLO sonucu önceden hazır değilse (canlı kaynak, ilk kare) bizim yöntemle eş zamanlı çalışır
        yolo_job = pool().submit(self.yolo, frame) if self.yolo is not None and ydets is None else None
        dets, probs, boxes = self.det(frame, self.tracker.hints() if self.args.hints else None)
        det_probs = {tuple(d.box): d.probs for d in dets}  # izlere üç sınıf olasılığını taşımak için
        det_src = {}
        if self.yolo is not None:  # melez: iki sistemin tespitleri birleştirilir
            from drone.evaluate import is_hit
            from drone.hybrid import fuse, ours_only_threshold
            fused = fuse([(d.box, d.prob) for d in dets], ydets if yolo_job is None else yolo_job.result(),
                         ours_only_threshold(self.args.ours_only_min, self.det.gen.cam_moving))
            if self.gate is not None:
                fused = self.gate(fused, frame.shape[0] * frame.shape[1], self.det.box_activity)
            before = fused
            if self.static is not None:
                fused = self.static(fused, self.det.gen.cam_moving, self.det.box_activity)
            if self.night is not None:
                fused = self.night(fused, self.det.weak_dets,
                                   ours_only_threshold(self.args.ours_only_min, self.det.gen.cam_moving),
                                   self.det.gen.cam_moving)
            if self.flock is not None:
                fused = self.flock(fused, self.det.timings)
            if self.look is not None:
                fused = self.look(frame, fused, before)
            for fb, _, src in fused:
                det_src[tuple(fb)] = src
                if src == "ikisi":  # kutu YOLO'nun; olasılıklar eşleşen bizim tespitten
                    m = next((d for d in dets if is_hit(fb, [d.box])), None)
                    if m is not None:
                        det_probs[tuple(fb)] = m.probs
            raw = [(b, sc) for b, sc, _ in fused]
        else:
            raw = [(d.box, d.prob) for d in dets]
        self.times.append(time.perf_counter() - t0)
        conf_set = {tuple(b) for b, _ in self.tf(raw)}
        self.frame_idx += 1
        t = self.n_read / self.source.fps  # video zamanı (atlanan kareler dahil)
        events = self.tracker.update(raw, conf_set, t)
        for tr in self.tracker.tracks:
            if tr.misses == 0 and tuple(tr.box) in det_probs:
                tr.class_probs = det_probs[tuple(tr.box)]
            if tr.misses == 0:
                tr.det_source = det_src.get(tuple(tr.box), "bizim")
        for kind, tr in events:
            if kind == "onay":
                cx, cy = center(tr.box)
                self.log(f"HEDEF-{tr.id} onaylandı | güven {self.pct(tr)} | konum ({cx:.0f}, {cy:.0f}) px", "red", t)
                if self.v_sound.get():
                    try:
                        import winsound
                        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
                    except Exception:
                        pass
            else:
                self.log(f"HEDEF-{tr.id} izden düştü | izlenme {tr.duration:.1f} sn | en yüksek güven "
                         f"{self.pct(tr, tr.max_prob)}", "muted", t)
        self.ticks.append(time.perf_counter())
        self.last_frame = frame
        vis = self.draw(frame, boxes, probs, t, view)
        if self.v_panels.get():
            vis = np.hstack([vis, side_panels(self.det, prev, vis.shape[0])])
        self.record(vis)
        self.show(vis)
        self.update_target(frame)
        self.update_table(frame.shape)
        self.update_system(frame)
        self.update_status()

    def fit(self, frame):
        """Kareyi video alanına sığdır."""
        s = min(self.box[0] / frame.shape[1], self.box[1] / frame.shape[0])
        return cv2.resize(frame, (int(round(frame.shape[1] * s)), int(round(frame.shape[0] * s))),
                          interpolation=cv2.INTER_AREA)

    def draw(self, frame, boxes, probs, t, view=None):
        """view: fit(frame) önceden hesaplandıysa (üstüne çizilir)."""
        s = min(self.box[0] / frame.shape[1], self.box[1] / frame.shape[0])
        vis = self.fit(frame) if view is None else view
        H, W = vis.shape[:2]
        fs = 0.48 * max(1.0, W / 960)  # yazı boyutu video alanıyla büyür
        sb = lambda b: tuple(v * s for v in b)  # noqa: E731

        cx, cy = W // 2, H // 2  # merkez artı işareti
        for a, b in (((cx - 18, cy), (cx - 6, cy)), ((cx + 6, cy), (cx + 18, cy)),
                     ((cx, cy - 18), (cx, cy - 6)), ((cx, cy + 6), (cx, cy + 18))):
            cv2.line(vis, a, b, BGR["reticle"], 1, cv2.LINE_AA)
        if self.v_cands.get():
            for b, p in zip(boxes, probs):
                is_bird = self.bird_idx is not None and int(np.argmax(p)) == self.bird_idx
                x, y, w, h = (int(round(v)) for v in sb(b))
                cv2.rectangle(vis, (x, y), (x + w, y + h), BGR["bird"] if is_bird else BGR["cand"], 1)
        for tr in (self.tracker.tentative() if self.v_cands.get() else []):  # doğrulanmamış iz: yalnız taramada
            x, y, w, h = (int(round(v)) for v in sb(tr.box))
            cv2.rectangle(vis, (x, y), (x + w, y + h), BGR["amber"], 1, cv2.LINE_AA)
            tag(vis, f"? {self.pct(tr)}", (x, y - 6), BGR["amber"], 0.88 * fs)
        fps = self.eff_fps() if self.source is not None else 25
        for tr in self.tracker.active():
            pts = np.array([(px * s, py * s) for px, py in tr.trail], np.int32)
            if len(pts) > 1:
                cv2.polylines(vis, [pts], False, BGR["red_dim"], 1, cv2.LINE_AA)
            b = sb(tr.box)
            lost = tr.misses >= SHOW_LOST_AFTER
            col = BGR["amber"] if lost else BGR["red"]
            spd, _ = tr.speed_heading(fps)
            if spd > 10:  # tahmini rota: sabit hızla 1 sn sonrası (kesik çizgi)
                c0 = np.array(center(tr.box)) * s
                c1 = np.array(tr.future(fps)) * s
                for k in range(0, 10, 2):
                    a, e = c0 + (c1 - c0) * k / 10, c0 + (c1 - c0) * (k + 1) / 10
                    cv2.line(vis, tuple(int(v) for v in a), tuple(int(v) for v in e), col, 1, cv2.LINE_AA)
                cv2.circle(vis, tuple(int(v) for v in c1), 4, col, 1, cv2.LINE_AA)
            brackets(vis, b, col, 1 if lost else 2)
            note = (" (tahmin)" if tr.predicted else " (kayip?)") if lost else ""
            tag(vis, f"HEDEF-{tr.id} {self.pct(tr)}{note}", (b[0] - 4, b[1] - 10), col, fs)
        live = self.source is not None and self.source.kind in ("camera", "stream")
        hud = ("CANLI " if live else f"VIDEO {fmt_t(t)} ") + datetime.datetime.now().strftime("%H:%M:%S")
        tag(vis, hud, (8, H - 10), (220, 220, 220), fs)
        if self.writer is not None or self.v_record.get():
            (tw, _), _ = cv2.getTextSize("KAYIT", cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            cv2.circle(vis, (W - tw - 22, H - 15), 5, BGR["red"], -1, cv2.LINE_AA)
            tag(vis, "KAYIT", (W - tw - 10, H - 10), (220, 220, 220), fs)
        return vis

    def record(self, vis):
        if not self.v_record.get():
            return
        if self.writer is None:
            OUT.mkdir(parents=True, exist_ok=True)
            path = OUT / f"kayit_{datetime.datetime.now():%Y%m%d_%H%M%S}.mp4"
            size = (vis.shape[1], vis.shape[0])
            self.writer = (cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.eff_fps(), size),
                           size, path.relative_to(ROOT).as_posix())
            self.log(f"Kayıt dosyası: {self.writer[2]}", "accent")
        w, size, _ = self.writer
        w.write(vis if (vis.shape[1], vis.shape[0]) == size else cv2.resize(vis, size))

    def show(self, vis):
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        img = Image.frombuffer("RGB", (rgb.shape[1], rgb.shape[0]), rgb, "raw", "RGB", 0, 1)  # kopyasız
        if self._photo is not None and (self._photo.width(), self._photo.height()) == img.size:
            self._photo.paste(img)  # aynı boyutta mevcut resmi güncellemek yenisini oluşturmaktan hızlı
            return
        self._photo = ImageTk.PhotoImage(img)
        self.video.configure(image=self._photo)

    def show_placeholder(self, text):
        W = self.box[0]
        img = np.full((min(self.box[1], int(W * 9 / 16)), W, 3), 12, np.uint8)
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)
        cv2.putText(img, text, ((W - tw) // 2, img.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (150, 150, 150), 1, cv2.LINE_AA)
        self.show(img)

    def angles(self, cx, cy, shape):
        H, W = shape[:2]
        f = (W / 2) / math.tan(math.radians(self.args.hfov) / 2)
        return math.degrees(math.atan((cx - W / 2) / f)), math.degrees(math.atan((H / 2 - cy) / f))

    def where(self, tr, shape):
        cx, cy = center(tr.box)
        if self.args.hfov:
            az, el = self.angles(cx, cy, shape)
            return f"{az:+.1f} / {el:+.1f}"
        return f"{cx:.0f}, {cy:.0f}"

    def update_target(self, frame):
        act = self.tracker.active()
        if not act:
            self.target_img.configure(image=self._blank)
            self._target_photo = None
            self.target_txt.configure(text="hedef yok")
            return
        tr = max(act, key=lambda t: (t.misses == 0, t.prob))
        x, y, w, h = tr.box
        side = int(max(64, 4 * max(w, h)))
        cx, cy = center(tr.box)
        H, W = frame.shape[:2]
        x0 = int(np.clip(cx - side / 2, 0, max(W - side, 0)))
        y0 = int(np.clip(cy - side / 2, 0, max(H - side, 0)))
        crop = frame[y0:y0 + side, x0:x0 + side]
        k = 150 / max(crop.shape[:2])
        view = np.zeros((150, 150, 3), np.uint8)
        small = cv2.resize(crop, (int(crop.shape[1] * k), int(crop.shape[0] * k)), interpolation=cv2.INTER_CUBIC)
        view[:small.shape[0], :small.shape[1]] = small
        brackets(view, ((x - x0) * k, (y - y0) * k, w * k, h * k), BGR["red"], 1)
        self._target_photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
        self.target_img.configure(image=self._target_photo)
        lines = [f"HEDEF-{tr.id}", ""]
        cp = getattr(tr, "class_probs", ())
        if cp:  # kalibre üç sınıf olasılığı (scripts/calibration.py)
            cal = self.det.active_clf.calibrated(cp)
            names = {"drone": "drone", "bird": "kuş", "background": "arka plan"}
            lines.append(" · ".join(f"{names.get(c, c)} %{100 * v:.0f}" for c, v in zip(self.det.clf.classes, cal)))
            lines.append("(kalibre olasılık)")
        if self.yolo is not None:
            lines.append(f"kaynak  {SRC_NAMES.get(getattr(tr, 'det_source', 'bizim'), 'bizim')}")
        lines += [f"ham     %{100 * tr.prob:.0f} (en yüksek %{100 * tr.max_prob:.0f})",
                 f"boyut   {w:.0f} x {h:.0f} px",
                 f"konum   {cx:.0f}, {cy:.0f} px"]
        if self.args.hfov:
            az, el = self.angles(cx, cy, frame.shape)
            lines.append(f"az/el   {az:+.1f}° / {el:+.1f}°")
        spd, hdg = tr.speed_heading(self.eff_fps())
        lines.append(f"hız     {spd:.0f} px/sn, yön {hdg:.0f}°" if spd > 10 else "hız     duruyor")
        lines.append(f"izlenme {tr.duration:.1f} sn")
        if tr.misses >= SHOW_LOST_AFTER:
            lines.append(f"son {tr.misses} karede görülmedi" + (" (Kalman tahmini)" if tr.predicted else ""))
        self.target_txt.configure(text="\n".join(lines))

    def pct(self, tr, v=None):
        """Hedefin drone olma olasılığı, yüzde (varsayılan: son karedeki). Bizim CNN'in olasılığıysa ve kalibrasyon
        varsa kalibre değer (scripts/calibration.py; ham 0,75 gerçekte ~%48), yoksa ham CNN ya da YOLO11n güveni."""
        cp = getattr(tr, "class_probs", ())
        if v is None:
            v = float(cp[self.det.clf.classes.index("drone")]) if len(cp) else tr.prob
        if len(cp) and self.det.active_clf.iso is not None:
            v = float(np.interp(v, *self.det.active_clf.iso))
        return f"%{100 * v:.0f}"

    def update_table(self, shape):
        self.table.delete(*self.table.get_children())
        rows = sorted(self.tracker.tracks, key=lambda t: (t.id is None, t.id or 0))
        for tr in rows:
            if tr.id is None and tr.misses > 0:
                continue
            if tr.id is None:
                if not self.v_cands.get():  # doğrulanmamış izler yalnız tarama açıkken listelenir
                    continue
                name, state, tg = "-", "doğrulanıyor", "dogrula"
            elif tr.misses <= ACTIVE_WITHIN and tr.predicted:
                name, state, tg = f"HEDEF-{tr.id}", "TAHMİN", "tahmin"
            elif tr.misses <= ACTIVE_WITHIN:
                name, state, tg = f"HEDEF-{tr.id}", "ONAYLI", "onay"
            else:
                name, state, tg = f"HEDEF-{tr.id}", "kayıp", "kayip"
            spd, hdg = tr.speed_heading(self.eff_fps())
            self.table.insert("", "end", values=(name, state, self.where(tr, shape),
                                                 f"{spd:.0f} px/s {hdg:.0f}°" if spd > 10 else "duruyor",
                                                 self.pct(tr), f"{tr.duration:.1f}s"), tags=(tg,))

    def update_system(self, frame):
        tm = self.det.timings
        m = float(np.mean(self.times)) if self.times else 0
        self.sys["Çözünürlük"].configure(text=f"{frame.shape[1]} x {frame.shape[0]}")
        span = self.ticks[-1] - self.ticks[0] if len(self.ticks) > 1 else 0
        self.sys["Hız"].configure(text=(f"{(len(self.ticks) - 1) / span:.0f} FPS" if span else "-")
                                  + (f" (tespit {1000 * m:.0f} ms)" if m else ""))
        self.sys["Aday / kare"].configure(text=str(tm.get("n_aday", "-")))
        self.sys["Aday aşaması"].configure(text=f"{1000 * tm.get('aday', 0):.1f} ms")
        self.sys["Kırpma + CNN"].configure(text=f"{1000 * (tm.get('kırpma', 0) + tm.get('cnn', 0)):.1f} ms")
        self.sys["Kayıt"].configure(text=self.writer[2] if self.writer else "kapalı")
        self.sys["Mod"].configure(text=("melez: bizim + YOLO11n" + (" + sabit süzgeç" if self.static is not None else "")
                                   + (" + sürü kuralı" if self.flock is not None else "")
                                   + (" + gece kuralı" if self.night is not None else ""))
                                  if self.yolo is not None else "bizim sistem")
        gen = self.det.gen
        cond = gen.condition if gen.vis is not None else "normal"
        auto = gen.vis is not None and gen.vis.cfg.get("mode") == "auto"
        fix = VIS_FIX.get(cond, "")
        if cond == "gece" and tm.get("esik", self.det.threshold) > self.det.threshold:
            fix = f"CNN eşiği {tm['esik']:.2f}"  # enhance.night_threshold
        txt = LABELS[cond] + (" (oto)" if auto else "") + (f" | {fix}" if cond != "normal" else "")
        self.sys["Görüş"].configure(text=txt if gen.vis is not None else "iyileştirme kapalı",
                                    fg=C["text"])
        if gen.cam is None:
            cam = "denetim kapalı"
        elif gen.cam_moving:
            cam = "hareket ediyor (tek kare modu" + (", yalnız-bizim tespit yok)" if self.yolo is not None else ")")
        else:
            cam = "sabit"
        self.sys["Kamera"].configure(text=cam)
        # görüş koşulu değişimleri olay günlüğüne yazılmaz (sık değişir, İHA olayı değildir); sistem panelinde görünür

    def update_status(self):
        if self.it is None:
            st, bg = ("BİTTİ", C["line"]) if self.kind else ("BEKLEMEDE", C["line"])
        elif self.paused:
            st, bg = "DURAKLATILDI", C["amber"]
        else:
            st, bg = ("CANLI" if self.source is not None and self.source.kind in ("camera", "stream") else "İZLENİYOR"), C["green"]
        self.state_lbl.configure(text=st, bg=bg)
        if self.kind is None:
            return
        if self.it is None:
            self.alarm.configure(text="KAYNAK SONA ERDİ", bg=C["line"])
            self.alarm_sub.configure(text="R: baştan oynat   O: başka video aç")
            return
        act, tent = self.tracker.active(), self.tracker.tentative()
        if act:
            self.alarm.configure(text="UYARI: İHA TESPİT EDİLDİ", bg=C["red"] if self.blink else C["red_dim"])
            self.alarm_sub.configure(text=f"{len(act)} aktif hedef  |  " +
                                     ", ".join(f"HEDEF-{t.id}" for t in act))
        elif tent:
            self.alarm.configure(text="DOĞRULANIYOR", bg=C["amber"])
            self.alarm_sub.configure(text="olası hedef: zamansal doğrulama bekleniyor (son 5 karenin 3'ü)")
        else:
            self.alarm.configure(text="TEMİZ", bg=C["green"])
            self.alarm_sub.configure(text="gökyüzü izleniyor, onaylı hedef yok")

    def tick(self):
        self.clock.configure(text=datetime.datetime.now().strftime("%d.%m.%Y  %H:%M:%S"))
        self.blink = not self.blink
        self.update_status()
        self.root.after(400, self.tick)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--input")
    src.add_argument("--camera", type=int)
    ap.add_argument("--run", default=str(ROOT / "models" / "cnn3mb_zor2"),
                    help="CNN (zor negatif + zor pozitif ikinci tur; önceki: models/cnn3mb_negatif; "
                         "zor negatifsiz tüm hava: models/cnn3mb_tumhava; temiz hava: models/cnn3mb)")
    ap.add_argument("--config", default=str(ROOT / "configs" / "tum_hava.yaml"), help="ayar (uyarlamasız: configs/default.yaml)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--motion-min", type=float, default=0.75, help="<0 = hareket koşulu kapalı")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--width", type=int, help="video alanı genişliği (px); verilmezse ekrana göre seçilir")
    ap.add_argument("--no-kalman", action="store_true", help="iz takibinde Kalman filtresini kapat")
    ap.add_argument("--hybrid", nargs="?",
                    const=str(ROOT / "runs" / "yolo" / "yolo11n_gercek_1280" / "weights" / "best.pt"),
                    help="melez mod: YOLO11n ağırlıkları da çalışır, tespitler birleştirilir (varsayılan: gerçek veriyle "
                         "eğitilen YOLO11n'nin 1280 piksel girişte ince ayarı; benzetimli yağmur / kar / gecede karmaşık "
                         "arka plan duyarlılığı 0,44–0,54 -> 0,75–0,78. Önceki: runs/yolo/yolo11n_gercek, --yolo-imgsz 640 "
                         "--yolo-conf 0.25 ile; gerçek gece ve FRED karanlık videolarında daha iyi). "
                         "Ultralytics gerekir")
    ap.add_argument("--yolo-imgsz", type=int, default=1280, help="melez: YOLO11n giriş boyutu (piksel, uzun kenar)")
    ap.add_argument("--yolo-conf", type=float, default=0.25,
                    help="melez: YOLO11n güven eşiği (yakalama odaklı ayar; önceki 0,35. Test videolarında duyarlılık "
                         "0,896 -> 0,929, gerçek gece Anti-UAV 0,845 -> 0,899, benzetimli gece/yağmur/kar karmaşık "
                         "arka plan 0,45/0,70/0,62 -> 0,50/0,75/0,69; yanlış alarm 0,045 -> 0,140)")
    ap.add_argument("--temporal", default="2/5",
                    help="zamansal onay k/n: son n karenin en az k'sında görülen tespit onaylanır (önceki 3/5; 2/5 ile "
                         "ilk onay ortalama 3,3 yerine 2,3 karede)")
    ap.add_argument("--second-look", default="320:0.5",
                    help="melez: izlenen hedef kaybolunca yakından ikinci bakış, kırpıntı:güven (kapatmak için: "
                         "--second-look=). Benzetimli hava ortalama duyarlılığı 0,873 -> 0,880, yanlış alarm 0,140 -> "
                         "0,148; gerçek gece Anti-UAV 0,899 -> 0,903, yanlış alarm 0,026 -> 0,044")
    ap.add_argument("--gate", default="bizim:0.005",
                    help="melez: düşük güven kapısı; bizim:0.005 = yalnız bizim sistemin bulduğu, kare alanının %%0,5'inden "
                         "büyük kutular atılır (yan yana yağmur çizgileri tek büyük cisim sanılıyor). Önceki sınır 0.05'e "
                         "göre yoğun yağmurda yanlış alarm 0,286 -> 0,252, tek görüntülerde 0,135 -> 0,105; bedeli yakın "
                         "çekim Mendeley drone'larında duyarlılık 0,905 -> 0,897. iz:10 = 0,35 altı YOLO "
                         "kutusu yalnız son 10 karede yakınında güçlü tespit varsa kalır. '+' ile birleşir. Boş (\"\") = kapalı")
    ap.add_argument("--max-area", type=float, default=0.2,
                    help="melez: kare alanının bu oranından büyük YOLO drone kutuları atılır (dikey çekimde ağaç dallarına "
                         "verilen dev kutular; kuş videolarında alarmlı kare %%5,3 -> %%1,1, yakın çekim Mendeley "
                         "drone'larında duyarlılık 0,973 -> 0,926). Negatif = kapalı")
    ap.add_argument("--ours-only-min", type=float, default=0.7,
                    help="melez: yalnız bizim sistemin bulduğu tespitler için en düşük CNN olasılığı (ikinci tur CNN ile "
                         "0,6–0,9 taramasında seçildi; önceki CNN için 0,9)")
    ap.add_argument("--static-filter", default="25/5",
                    help="melez: sabit nesne süzgeci pencere/en az görülme; yalnız YOLO'nun bulduğu, son 25 karede en az 5 kez "
                         "aynı yerde görülen ve kutusunda hareket olmayan tespitler düşer (test videolarında yanlış alarm "
                         "0,121 -> 0,067, duyarlılık değişmedi). Boş (\"\") = kapalı")
    ap.add_argument("--flock", default="det:4",
                    help="melez: kuş sürüsü kuralı; karede hareket elemesini geçen en az 4 aday varsa yalnız bizim "
                         "sistemin bulduğu tespitler düşer, YOLO'nun bulduklarına dokunulmaz (kuş videolarında alarmlı "
                         "kare %%13,1 -> %%3,3, drone duyarlılığı değişmedi). Aynı karede 4+ drone varsa bizim "
                         "bulduklarımız da düşer. Boş (\"\") = kapalı")
    ap.add_argument("--night-mover", default="25/5",
                    help="melez: gece kuralı pencere/en az görülme; gecede eşik (0,9) altında kalan, olasılığı 0,7 ve "
                         "üstü bizim tespitlerden son 25 karede aynı yerde 5 kezden az görülenler (yer değiştirenler) "
                         "eklenir (test videolarında hafif gece karmaşık arka plan duyarlılığı 0,607 -> 0,646, yanlış "
                         "alarm 0,045 -> 0,049). Boş (\"\") = kapalı")
    ap.add_argument("--hints", action="store_true",
                    help="takip destekli aday: onaylı izin tahmini konumu CNN'e ek aday olarak verilir (deneysel)")
    ap.add_argument("--hfov", type=float, help="kameranın yatay görüş açısı (derece); verilirse az/el gösterilir")
    args = ap.parse_args()

    try:  # Windows'ta yüksek DPI ekranda bulanıklığı önle (pencere oluşturulmadan önce)
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    app = GCS(root, args)
    if args.input:
        root.after(200, lambda: app.start("input", args.input))
    elif args.camera is not None:
        root.after(200, lambda: app.start("camera", args.camera))
    root.mainloop()


if __name__ == "__main__":
    main()
