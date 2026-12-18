"""R.E.P.O. Monster Finder — aplikasi desktop untuk mengenali monster dari layar game secara langsung.

Cara pakai singkat (lihat README.md):
    python app.py                       # lokasi: ./model (fine-tune) bila ada; nama: ./model/dinov2_head.npz bila ada
    python app.py --namer gdino         # paksa nama dari Grounding DINO (eksperimen 1-2)
    python app.py --model PATH --monitor 1 --interval 1.5

Layar ditangkap dengan mss (hanya membaca tampilan layar, tidak menyentuh memori game).
Tekan F2 (atau tombol "Pindai") untuk menganalisis layar sekali, atau aktifkan mode otomatis.
"""
import argparse
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageTk

HERE = os.path.dirname(os.path.abspath(__file__))
BOX_COLOR = "#ff3b30"                               # kotak lokasi monster
VIEW_W = 820
SIKAP_COLOR = {"hindari": "#d32f2f", "hati-hati": "#ef6c00", "lawan": "#2e7d32"}   # warna label aksi


def parse_args():
    p = argparse.ArgumentParser(description="R.E.P.O. Monster Finder")
    p.add_argument("--model", default=os.path.join(HERE, "model"),
                   help="folder bobot hasil fine-tuning (berisi config.json). Kosong/tidak ada = zero-shot")
    p.add_argument("--classifier", default=os.path.join(HERE, "model", "dinov2_head.npz"),
                   help="classifier nama DINOv2 + regresi logistik (eksperimen 3)")
    p.add_argument("--namer", choices=["auto", "dinov2", "gdino"], default="auto",
                   help="penebak nama: auto = DINOv2 bila file --classifier ada, selain itu Grounding DINO")
    p.add_argument("--monsters", default=os.path.join(HERE, "monsters.json"))
    p.add_argument("--monitor", type=int, default=1, help="nomor monitor yang ditangkap (1 = utama)")
    p.add_argument("--interval", type=float, default=1.5, help="jeda mode otomatis (detik)")
    p.add_argument("--threshold", type=float, default=0.30, help="confidence minimum agar kotak digambar")
    p.add_argument("--hotkey", default="<f2>", help="hotkey global untuk memindai (format pynput)")
    p.add_argument("--no-overlay", action="store_true", help="jangan tampilkan hasil di atas layar game")
    p.add_argument("--window", default="R.E.P.O.",
                   help="judul jendela game yang dipotret (kosongkan '' untuk memotret seluruh monitor)")
    return p.parse_args()


def hotkey_label(hotkey):
    """'<f2>' -> 'F2', '<ctrl>+<f8>' -> 'Ctrl+F8' (untuk teks tombol)."""
    parts = [p.strip("<>") for p in hotkey.split("+")]
    return "+".join(p.upper() if len(p) <= 3 else p.capitalize() for p in parts)


class Overlay:
    """Lapisan tembus pandang di atas layar game (Windows): kotak di monster + panel hasil di sisi kanan.

    Tembus klik (mouse/keyboard tetap ke game). Saat layar dipotret, overlay dikosongkan sesaat agar tidak ikut terdeteksi."""
    KEY = "#010101"                                     # warna yang dibuat transparan
    PANEL_W = 380

    def __init__(self, root, mon):
        self.mon = mon
        self.win = tk.Toplevel(root)
        self.win.withdraw()                                    # atur dulu sebelum tampil, supaya tidak merebut fokus game
        self.win.overrideredirect(True)
        self.win.geometry(f"{mon['width']}x{mon['height']}+{mon['left']}+{mon['top']}")
        self.win.attributes("-topmost", True)
        self.win.attributes("-transparentcolor", self.KEY)     # TclError bila OS tidak mendukung
        try:
            self.win.attributes("-disabled", True)             # Windows: overlay tidak menerima input sama sekali
        except tk.TclError:
            pass
        self.canvas = tk.Canvas(self.win, bg=self.KEY, highlightthickness=0, width=mon["width"], height=mon["height"],
                                takefocus=0)
        self.canvas.pack(fill="both", expand=True)
        self.win.update_idletasks()
        set_window_click_through(self.win)                     # tembus klik + tidak pernah aktif (NOACTIVATE)
        self.win.deiconify()
        self.win.update_idletasks()
        set_window_click_through(self.win)                     # ulangi: Tk bisa membuat ulang jendela pembungkus saat tampil

    def place(self, mon):
        if mon != self.mon:
            self.mon = dict(mon)
            self.win.geometry(f"{mon['width']}x{mon['height']}+{mon['left']}+{mon['top']}")
            self.canvas.config(width=mon["width"], height=mon["height"])

    def show(self, res, thr):
        c, W = self.canvas, self.mon["width"]
        c.delete("all")
        x0, y0 = W - self.PANEL_W - 24, max(20, int(self.mon["height"] * 0.12))
        if res is None or res["score"] < thr:
            c.create_rectangle(x0, y0, x0 + self.PANEL_W, y0 + 44, fill="#111111", outline="#555555")
            c.create_text(x0 + 14, y0 + 22, anchor="w", fill="#bbbbbb", font=("Segoe UI", 11),
                          text="Tidak ada monster terdeteksi")
            return
        b = res["box"]
        c.create_rectangle(b[0], b[1], b[2], b[3], outline=BOX_COLOR, width=3)
        top = res["top3"][0]["monster"]
        color = SIKAP_COLOR.get(top.get("sikap"), "#616161")
        y = y0 + 14
        items = []
        items.append(c.create_text(x0 + 16, y, anchor="nw", fill="white", font=("Segoe UI", 18, "bold"), text=top["name"]))
        y += 38
        if top.get("aksi"):
            t = c.create_text(x0 + 24, y + 4, anchor="nw", fill="white", font=("Segoe UI", 11, "bold"), text=top["aksi"])
            bb = c.bbox(t)
            c.tag_lower(c.create_rectangle(bb[0] - 8, bb[1] - 4, bb[2] + 8, bb[3] + 4, fill=color, outline=color), t)
            y = bb[3] + 14
        for r, cand in enumerate(res["top3"]):
            c.create_text(x0 + 16, y, anchor="nw", fill=["#ff5a50", "#ffaa00", "#ffff00"][r], font=("Segoe UI", 11),
                          text=f"{r + 1}. {cand['monster']['name']}")
            c.create_text(x0 + self.PANEL_W - 16, y, anchor="ne", fill=["#ff5a50", "#ffaa00", "#ffff00"][r],
                          font=("Segoe UI", 11), text=f"{cand['score']:.2f}")
            y += 22
        y += 8
        if top.get("senjata"):
            t = c.create_text(x0 + 16, y, anchor="nw", fill="#bbbbbb", font=("Segoe UI", 10), width=self.PANEL_W - 32,
                              text=f"Senjata: {top['senjata']}")
            y = c.bbox(t)[3] + 8
        tips = top.get("tips") or []
        tips = [tips] if isinstance(tips, str) else tips
        for tip in tips[:3]:
            t = c.create_text(x0 + 16, y, anchor="nw", fill="white", font=("Segoe UI", 10), width=self.PANEL_W - 32,
                              text=f"• {tip}")
            y = c.bbox(t)[3] + 4
        bg = c.create_rectangle(x0, y0, x0 + self.PANEL_W, y + 10, fill="#111111", outline=color, width=2)
        c.tag_lower(bg)

    def clear(self):
        self.canvas.delete("all")

    def destroy(self):
        try:
            self.win.destroy()
        except Exception:
            pass


def _norm(text):
    return "".join(ch for ch in text.lower() if ch.isalnum())


def find_window_client_rect(title):
    """Windows: area isi (tanpa bingkai) jendela game, dalam piksel layar. None bila tidak ada.

    Jendela dianggap game bila judulnya, atau nama .exe-nya, sama dengan `title` setelah tanda baca dibuang
    ("R.E.P.O." -> "repo", cocok dengan judul "R.E.P.O." maupun REPO.exe). Bila ada beberapa, dipilih yang terbesar.
    """
    if sys.platform != "win32" or not title:
        return None
    import ctypes
    from ctypes import wintypes
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                    ctypes.POINTER(wintypes.DWORD)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    want, own_pid, found = _norm(title), os.getpid(), []

    def exe_name(hwnd):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == own_pid:
            return None
        h = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ""
        try:
            buf, n = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
            if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
                return os.path.splitext(os.path.basename(buf.value))[0]
            return ""
        finally:
            kernel32.CloseHandle(h)

    def client_rect(hwnd):
        rc = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rc)):
            return None
        pt = wintypes.POINT(0, 0)
        user32.ClientToScreen(hwnd, ctypes.byref(pt))
        w, h = rc.right - rc.left, rc.bottom - rc.top
        if w < 64 or h < 64:
            return None
        return {"left": pt.x, "top": pt.y, "width": w, "height": h}

    def callback(hwnd, _):
        try:
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            n = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            exe = exe_name(hwnd)
            if exe is None:  # jendela aplikasi ini sendiri
                return True
            if _norm(buf.value) == want or _norm(exe) == want:
                rect = client_rect(hwnd)
                if rect:
                    found.append(rect)
        except Exception:
            pass
        return True

    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(callback)
    user32.EnumWindows(proc, 0)
    return max(found, key=lambda r: r["width"] * r["height"]) if found else None


def set_window_click_through(win):
    """Windows: jendela tembus klik dan tidak muncul di taskbar."""
    if sys.platform != "win32":
        return
    import ctypes
    user32 = ctypes.windll.user32
    hwnd = user32.GetParent(win.winfo_id()) or win.winfo_id()
    style = user32.GetWindowLongW(hwnd, -20)                                   # GWL_EXSTYLE
    user32.SetWindowLongW(hwnd, -20, style | 0x80000 | 0x20 | 0x80 | 0x08000000)  # LAYERED|TRANSPARENT|TOOLWINDOW|NOACTIVATE


class App:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.detector = None
        self.busy = False
        self.auto = tk.BooleanVar(value=False)
        self.overlay_on = tk.BooleanVar(value=not args.no_overlay and sys.platform == "win32")
        self.overlay = None
        self.thr = tk.DoubleVar(value=args.threshold)
        self.results = queue.Queue()
        self.last = None                               # (gambar PIL, kandidat)
        self.hotkey_listener = None
        self.auto_job = None

        root.title("R.E.P.O. Monster Finder")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(1300, sw - 40), min(720, sh - 100)
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")
        root.minsize(min(900, w), min(560, h))
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.status = ttk.Label(root, text="Memuat model… (pertama kali butuh internet untuk mengunduh model dasar)",
                                relief="sunken", anchor="w", padding=(6, 2))
        self.status.pack(side="bottom", fill="x")

        left = ttk.Frame(root, padding=8)
        left.pack(side="left", fill="both", expand=True)
        key = hotkey_label(args.hotkey)
        self.canvas = tk.Label(left, text=f"Tekan Pindai ({key}) untuk menangkap layar game",
                               background="#111", foreground="#ddd", anchor="center")
        self.canvas.pack(fill="both", expand=True)

        right = ttk.Frame(root, padding=8, width=420)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        bar = ttk.Frame(right)
        bar.pack(fill="x")
        self.btn_scan = ttk.Button(bar, text=f"Pindai layar ({key})", command=self.scan, state="disabled")
        self.btn_scan.pack(side="left")
        ttk.Checkbutton(bar, text="Otomatis", variable=self.auto, command=self.toggle_auto).pack(side="left", padx=8)
        ttk.Checkbutton(bar, text="Overlay di game", variable=self.overlay_on, command=self.toggle_overlay).pack(side="left", padx=(0, 8))
        ttk.Button(bar, text="Buka gambar…", command=self.open_image).pack(side="left")

        thr_row = ttk.Frame(right)
        thr_row.pack(fill="x", pady=(10, 4))
        ttk.Label(thr_row, text="Confidence minimum").pack(side="left")
        self.thr_label = ttk.Label(thr_row, text=f"{self.thr.get():.2f}", width=5)
        self.thr_label.pack(side="right")
        ttk.Scale(right, from_=0.05, to=0.9, variable=self.thr, command=self.on_thr).pack(fill="x")

        ttk.Label(right, text="Lokasi monster", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(12, 2))
        self.loc_label = ttk.Label(right, text="-")
        self.loc_label.pack(anchor="w")
        ttk.Label(right, text="3 tebakan monster teratas", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(12, 4))
        cols = ("rank", "monster", "conf")
        self.table = ttk.Treeview(right, columns=cols, show="headings", height=3, selectmode="browse")
        for c, t, w in zip(cols, ["#", "Monster", "Confidence"], [40, 230, 120]):
            self.table.heading(c, text=t)
            self.table.column(c, width=w, anchor="center" if c != "monster" else "w")
        self.table.pack(fill="x")
        self.table.bind("<<TreeviewSelect>>", self.on_select)

        # kartu monster: nama, label aksi, senjata, dan tips untuk tebakan yang dipilih di tabel
        card = tk.Frame(right, bd=0, highlightthickness=1, highlightbackground="#9e9e9e", padx=12, pady=10)
        card.pack(fill="both", expand=True, pady=(14, 0))
        top = tk.Frame(card)
        top.pack(fill="x")
        self.card_name = tk.Label(top, text="Belum ada monster", font=("Segoe UI", 16, "bold"), anchor="w")
        self.card_name.pack(side="left")
        self.card_conf = tk.Label(top, text="", fg="#666666", font=("Segoe UI", 10))
        self.card_conf.pack(side="right")
        self.card_aksi = tk.Label(card, text="", fg="white", font=("Segoe UI", 11, "bold"), padx=8, pady=2)
        self.card_aksi.pack(anchor="w", pady=(6, 8))
        tk.Label(card, text="Senjata efektif", fg="#666666", font=("Segoe UI", 9)).pack(anchor="w")
        self.card_weapon = tk.Label(card, text="-", font=("Segoe UI", 10), anchor="w", justify="left", wraplength=370)
        self.card_weapon.pack(anchor="w", pady=(0, 8))
        tk.Label(card, text="Cara menghadapi", fg="#666666", font=("Segoe UI", 9)).pack(anchor="w")
        self.card_tips = tk.Label(card, text=f"Tekan {key} saat monster terlihat di layar.", font=("Segoe UI", 10),
                                  anchor="w", justify="left", wraplength=370)
        self.card_tips.pack(anchor="w", fill="x")
        self.card_note = tk.Label(card, text="", fg="#666666", font=("Segoe UI", 9), anchor="w", justify="left",
                                  wraplength=370)
        self.card_note.pack(anchor="w", side="bottom", fill="x")

        threading.Thread(target=self.load_model, daemon=True).start()
        self.start_hotkey()
        root.after(100, self.poll)

    # ---------------- model ----------------
    def load_model(self):
        try:
            from detector import MonsterDetector, load_monsters
            monsters = load_monsters(self.args.monsters)
            det = MonsterDetector(monsters, model_path=self.args.model, classifier_path=self.args.classifier,
                                  namer=self.args.namer)
            self.results.put(("ready", det))
        except Exception as e:                                         # model gagal dimuat
            self.results.put(("fatal", f"Model gagal dimuat:\n{type(e).__name__}: {e}"))

    # ---------------- input ----------------
    def own_window_rect(self):
        """Posisi jendela aplikasi di layar (x0, y0, x1, y1); dibaca di thread GUI."""
        try:
            self.root.update_idletasks()
            if self.root.state() == "iconic":            # aplikasi diminimalkan: tidak terlihat di layar
                return None
            x, y = self.root.winfo_rootx(), self.root.winfo_rooty()
            return (x - 10, y - 40, x + self.root.winfo_width() + 10, y + self.root.winfo_height() + 10)  # + bingkai jendela
        except Exception:
            return None

    def capture(self, mask=None):
        """Potret jendela game (bila ditemukan) atau seluruh monitor. Mengembalikan (gambar, area layar yang dipotret)."""
        import mss
        with mss.mss() as sct:
            region = find_window_client_rect(self.args.window)
            if region is None:
                if self.args.monitor >= len(sct.monitors):
                    raise RuntimeError(f"Monitor {self.args.monitor} tidak ada (tersedia 1–{len(sct.monitors) - 1})")
                region = dict(sct.monitors[self.args.monitor])
                region["sumber"] = "monitor"
            else:
                region["sumber"] = "jendela"
            shot = sct.grab({k: region[k] for k in ["left", "top", "width", "height"]})
            img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        for x0, y0, x1, y1 in (mask or []):
            # hitamkan jendela aplikasi sendiri bila menutupi area yang dipotret
            ImageDraw.Draw(img).rectangle([x0 - region["left"], y0 - region["top"], x1 - region["left"], y1 - region["top"]],
                                          fill=(0, 0, 0))
        return img, region

    def scan(self, img=None):
        if self.detector is None:
            self.set_status("Model belum siap.")
            return
        if self.busy:
            return
        self.busy = True
        self.set_status("Menganalisis…")
        if img is not None:                              # "Buka gambar…": tidak perlu memotret layar
            threading.Thread(target=self.work, args=(img, None), daemon=True).start()
            return
        mask = [r for r in [self.own_window_rect()] if r]   # jendela aplikasi dihitamkan di potret
        if self.overlay:                                 # kosongkan overlay sesaat supaya tidak ikut terpotret
            self.overlay.clear()
            self.root.update()
            self.root.after(80, lambda: self.grab_and_work(mask))
        else:
            self.grab_and_work(mask)

    def grab_and_work(self, mask):
        try:
            img, region = self.capture(mask)
        except Exception as e:
            self.results.put(("error", f"{type(e).__name__}: {e}"))
            return
        finally:
            if self.overlay and self.last and getattr(self, "last_live", False):
                self.update_overlay(self.last[1], self.thr.get())    # tampilkan lagi hasil sebelumnya
        threading.Thread(target=self.work, args=(img, region), daemon=True).start()

    def work(self, img, region):
        try:
            if img.width < 64 or img.height < 64:
                raise RuntimeError("Gambar terlalu kecil")
            res, dt = self.detector.detect(img.convert("RGB"), k=3)
            self.results.put(("result", (img, res, dt, region)))
        except Exception as e:
            self.results.put(("error", f"{type(e).__name__}: {e}"))

    def open_image(self):
        path = filedialog.askopenfilename(title="Pilih screenshot R.E.P.O.",
                                          filetypes=[("Gambar", "*.png *.jpg *.jpeg *.bmp *.webp"), ("Semua", "*.*")])
        if not path:
            return
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("Gambar tidak valid", f"File tidak bisa dibuka sebagai gambar:\n{e}")
            return
        self.scan(img)

    def toggle_auto(self):
        if self.auto_job is not None:                  # cegah dua loop otomatis berjalan bersamaan
            self.root.after_cancel(self.auto_job)
            self.auto_job = None
        if self.auto.get():
            self.set_status("Mode otomatis aktif")
            self.auto_job = self.root.after(10, self.auto_tick)

    def auto_tick(self):
        self.auto_job = None
        if not self.auto.get():
            return
        if not self.busy and self.detector is not None:
            self.scan()
        self.auto_job = self.root.after(int(self.args.interval * 1000), self.auto_tick)

    def start_hotkey(self):
        try:
            from pynput import keyboard
            # callback berjalan di thread pynput: kirim lewat antrean, diproses di thread GUI (poll)
            self.hotkey_listener = keyboard.GlobalHotKeys({self.args.hotkey: lambda: self.results.put(("hotkey", None))})
            self.hotkey_listener.start()
        except Exception as e:                                         # hotkey opsional
            print(f"Hotkey global tidak aktif ({e}); gunakan tombol Pindai.", file=sys.stderr)

    # ---------------- tampilan ----------------
    def poll(self):
        try:
            while True:
                kind, payload = self.results.get_nowait()
                if kind == "hotkey":
                    self.scan()
                elif kind == "ready":
                    self.detector = payload
                    self.btn_scan.config(state="normal")
                    self.set_status(f"Siap · lokasi: Grounding DINO {payload.model_name} · nama: {payload.namer_name} · "
                                    f"{payload.device.upper()} · {len(payload.monsters)} monster")
                elif kind == "fatal":
                    self.set_status("Model gagal dimuat")
                    messagebox.showerror("Model gagal dimuat", payload)
                elif kind == "error":
                    self.busy = False
                    self.set_status(f"Gagal: {payload}")
                elif kind == "result":
                    self.busy = False
                    img, res, dt, region = payload
                    self.last = (img, res)
                    self.last_live = region is not None
                    self.last_region = region
                    self.render()
                    top = res["score"] if res else 0.0
                    note = "" if top >= self.thr.get() else " · kemungkinan tidak ada monster (confidence rendah)"
                    src = "" if region is None else (" · dipotret: jendela game" if region.get("sumber") == "jendela"
                                                     else " · dipotret: seluruh monitor (jendela game tidak ditemukan)")
                    self.set_status(f"Selesai dalam {dt:.2f} s{src} · lokasi: Grounding DINO {self.detector.model_name} · "
                                    f"nama: {self.detector.namer_name} · {self.detector.device.upper()}{note}")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def on_thr(self, _=None):
        self.thr_label.config(text=f"{self.thr.get():.2f}")
        if self.last:
            self.render()

    def render(self):
        img, res = self.last
        thr = self.thr.get()
        s = VIEW_W / img.width
        view = img.resize((VIEW_W, max(1, round(img.height * s))))
        d = ImageDraw.Draw(view)
        shown = res is not None and res["score"] >= thr
        if shown:                                      # satu kotak + 3 tebakan di atasnya
            b = [v * s for v in res["box"]]
            d.rectangle(b, outline=BOX_COLOR, width=3)
            lines = [f"{r + 1}. {t['monster']['name']} {t['score']:.2f}" for r, t in enumerate(res["top3"])]
            ty = max(0, b[1] - 13 * len(lines) - 4)
            d.rectangle([b[0], ty, b[0] + 170, ty + 13 * len(lines) + 2], fill="#000000")
            for r, line in enumerate(lines):
                d.text((b[0] + 4, ty + 1 + 13 * r), line, fill=["#ff5a50", "#ffaa00", "#ffff00"][r])
        self.photo = ImageTk.PhotoImage(view)
        self.canvas.config(image=self.photo, text="")
        self.update_overlay(res, thr)

        self.table.delete(*self.table.get_children())
        if res is None:
            self.loc_label.config(text="-")
            self.clear_card("Tidak ada kandidat monster di layar.")
            return
        x0, y0, x1, y1 = res["box"]
        self.loc_label.config(text=f"x {x0:.0f}, y {y0:.0f}, lebar {x1 - x0:.0f}, tinggi {y1 - y0:.0f} piksel\n"
                                   f"confidence kotak {res['score']:.2f}"
                                   + ("" if shown else f" < batas {thr:.2f}: kotak tidak digambar"))
        for r, t in enumerate(res["top3"]):
            self.table.insert("", "end", iid=str(r), values=(r + 1, t["monster"]["name"], f"{t['score']:.2f}"))
        self.table.selection_set("0")
        self.show_tips(res["top3"][0], rank=0, low=not shown)

    def on_select(self, _=None):
        sel = self.table.selection()
        if sel and self.last and self.last[1] and int(sel[0]) < len(self.last[1]["top3"]):
            r = int(sel[0])
            self.show_tips(self.last[1]["top3"][r], rank=r, low=self.last[1]["score"] < self.thr.get())

    def clear_card(self, msg):
        self.card_name.config(text="Belum ada monster")
        self.card_conf.config(text="")
        self.card_aksi.config(text="", bg=self.card_aksi.master.cget("bg"))
        self.card_weapon.config(text="-")
        self.card_tips.config(text=msg)
        self.card_note.config(text="")

    def show_tips(self, cand, rank=0, low=False):
        m = cand["monster"]
        tips = m.get("tips") or []
        if isinstance(tips, str):                      # format lama monsters.json
            tips = [tips]
        self.card_name.config(text=m["name"])
        self.card_conf.config(text=f"tebakan #{rank + 1} · {cand['score']:.2f}")
        aksi = m.get("aksi", "")
        self.card_aksi.config(text=aksi, bg=SIKAP_COLOR.get(m.get("sikap"), "#616161") if aksi
                              else self.card_aksi.master.cget("bg"))
        self.card_weapon.config(text=m.get("senjata") or "-")
        self.card_tips.config(text="\n".join(f"• {t}" for t in tips) if tips else "Tips belum tersedia.")
        notes = []
        if low:
            notes.append("Confidence kotak rendah: bisa jadi tidak ada monster di layar.")
        if rank > 0:
            notes.append("Ini tebakan alternatif. Pastikan dengan melihat monsternya.")
        self.card_note.config(text=" ".join(notes))

    def toggle_overlay(self):
        if not self.overlay_on.get():
            if self.overlay:
                self.overlay.destroy()
                self.overlay = None
        elif self.last and getattr(self, "last_live", False):
            self.update_overlay(self.last[1], self.thr.get())

    def update_overlay(self, res, thr):
        # overlay hanya untuk hasil pindaian layar (bukan "Buka gambar…")
        if not self.overlay_on.get() or not getattr(self, "last_live", False):
            if self.overlay:
                self.overlay.clear()
            return
        try:
            region = {k: self.last_region[k] for k in ["left", "top", "width", "height"]}
            if self.overlay is None:
                self.overlay = Overlay(self.root, region)
            else:
                self.overlay.place(region)
            self.overlay.show(res, thr)
        except Exception as e:                          # overlay opsional: aplikasi tetap jalan tanpanya
            self.overlay_on.set(False)
            self.overlay = None
            self.set_status(f"Overlay tidak tersedia: {type(e).__name__}: {e}")

    def set_status(self, text):
        self.status.config(text=text)

    def close(self):
        if self.overlay:
            self.overlay.destroy()
        if self.hotkey_listener:
            self.hotkey_listener.stop()
        self.root.destroy()


def main():
    args = parse_args()
    if not os.path.exists(args.monsters):
        print(f"monsters.json tidak ditemukan: {args.monsters}", file=sys.stderr)
        sys.exit(1)
    if sys.platform == "win32":                        # koordinat Tk = piksel layar asli (penting untuk overlay)
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass
    root = tk.Tk()
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
