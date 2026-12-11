# KnitCount display for the live counter (V5.1).

import os
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PANEL_W = 440
VIDEO_H = 720          # the camera picture is scaled to this height

# colours (RGB)
BG = (231, 222, 206)
CARD = (255, 252, 246)
LINE = (174, 159, 137)
INK = (41, 37, 32)
SOFT = (74, 64, 52)
GREEN = (48, 94, 64)
YELLOW = (224, 190, 115)
ORANGE = (173, 107, 48)
RED = (162, 62, 58)
BLUE = (91, 111, 135)


def yarn_icon(d, x, y, size=36, colour=INK):
    def pt(a,b): return (x+a*size/40, y+b*size/40)
    width=max(1,round(size/20))
    d.ellipse((*pt(5,12), *pt(30,37)), outline=colour,width=width)
    for offset in (0,5,10):
        d.arc((*pt(5+offset,12),*pt(30,37)), 85,280,fill=colour,width=width)
    d.line([pt(9,34),pt(28,16),pt(37,3)],fill=colour,width=width)
    d.line([pt(2,6),pt(33,24)],fill=colour,width=width)
    d.ellipse((*pt(0,3),*pt(4,7)),fill=colour)


def _find_font(bold=False):
    names = (["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"])
    dirs = [os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")]
    mac = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
           "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf"]
    linux = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    candidates = [os.path.join(d, n) for d in dirs for n in names] + mac + linux
    try:
        import matplotlib
        candidates.append(os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf",
                                       "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"))
    except Exception:
        pass
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


class Dashboard:
    def __init__(self):
        self.reg, self.bold = _find_font(False), _find_font(True)
        self._cache = {}
        self.heading = next((p for p in [os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", n) for n in ("ITCKRIST.TTF", "comic.ttf", "georgia.ttf")] if os.path.isfile(p)), None)
        self.max_w, self.max_h = screen_limits()
        self._panel_image = None
        self._panel_time = -float("inf")
        self._panel_key = None
        self._banner_key = None
        self._banner_image = None
        try:
            self.brand_font = ImageFont.truetype(self.heading, 25) if self.heading else self.font(25, True)
        except Exception:
            self.brand_font = self.font(25, True)

    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self._cache:
            path = self.bold if bold else self.reg
            try:
                self._cache[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default(size)
            except Exception:
                self._cache[key] = ImageFont.load_default()
        return self._cache[key]

    def text(self, d, xy, s, size, fill=INK, bold=False, anchor="la", max_width=None):
        f = self.font(size, bold)
        if max_width is None:
            max_width = xy[0] - 18 if anchor == "ra" else PANEL_W - xy[0] - 18
        if d.textlength(s, font=f) > max_width:
            while s and d.textlength(s + "…", font=f) > max_width:
                s = s[:-1]
            s = s.rstrip() + "…"
        d.text(xy, s, font=f, fill=fill, anchor=anchor)

    def pill(self, d, x, y, label, colour, size=17):
        f = self.font(size, True)
        w = d.textlength(label, font=f)
        d.rounded_rectangle((x, y, x + w + 28, y + size + 16), radius=(size + 16) // 2, fill=colour)
        dark = (0.2126*colour[0]+0.7152*colour[1]+0.0722*colour[2]) > 150
        d.text((x + 14, y + 8), label, font=f, fill=(20, 20, 20) if dark else (255, 255, 255))
        return x + w + 28

    def key(self, d, x, y, k, label, on=None):
        f, fb = self.font(14), self.font(14, True)
        kw = d.textlength(k, font=fb) + 14
        d.rounded_rectangle((x, y, x + kw, y + 24), radius=6, fill=CARD, outline=LINE)
        d.text((x + 7, y + 4), k, font=fb, fill=INK)
        colour = SOFT if on is None else (GREEN if on else SOFT)
        lab = label if on is None else f"{label} {'on' if on else 'off'}"
        d.text((x + kw + 6, y + 4), lab, font=f, fill=colour)

    def status(self, s):
        if s["calibrating"]:
            return "Calibrating", YELLOW
        if s["phase"] == "TURNING":
            return "Turning", BLUE
        if s["phase"] == "FAST_CALIBRATION":
            return "Recovering after turn", YELLOW
        if s["not_calibrated"]:
            return "Not calibrated", SOFT
        if not s["hand_visible"]:
            return "Hand not visible", ORANGE
        return "Knitting", GREEN

    def banner(self, s):
        if s.get("photo_view"):
            colour = {"off": RED, "unsure": ORANGE}.get(s["check_kind"], GREEN)
            return "PHOTO CHECK  ·  any key: back to the camera  ·  L: wrong count, retake", colour
        if s.get("photo_countdown"):
            return "PHOTO  ·  hold the needle up, V side to the camera, fingers off the ends", YELLOW
        if s.get("photo_counting"):
            return "Counting the stitches in the photo...", YELLOW
        if s["calibrating"]:
            return f"CALIBRATING  ·  knit exactly {s['cal_stitches']} stitches, then press C", YELLOW
        if s["phase"] == "TURNING":
            return "TURNING  ·  start the next row when ready  (N to override)", BLUE
        if s["phase"] == "FAST_CALIBRATION":
            return "Keep knitting normally  ·  recovering after the turn", YELLOW
        if s["check_kind"] == "off" and s["check_line"]:
            return s["check_line"].split(" | ")[0], RED
        if s["warning"].startswith("OVERCOUNT"):
            return f"OFF PATTERN  ·  {s['stitch']} stitches in a row of {s['per_row']}  ·  turn (N) or fix with -", RED
        if s["not_calibrated"]:
            return "Press C to calibrate  ·  both hands in view, hold still 1 s, then knit", SOFT
        return None

    def panel(self, s, H):
        img = Image.new("RGB", (PANEL_W, H), BG)
        d = ImageDraw.Draw(img)
        x0, y = 20, 14
        yarn_icon(d, x0, y, 32)
        d.text((x0+40,y), "KnitCount", font=self.brand_font, fill=INK)
        who = f"{s['person']}  ·  {s['hand'] or 'hand: auto'}  ·  {s['feature']}"
        self.text(d, (x0+40, y + 30), who, 13, SOFT, max_width=350)
        y += 52
        label, colour = self.status(s)
        self.pill(d, x0, y, label, colour)
        y += 37

        # row and stitch
        self.text(d, (x0, y), f"Row {s['row']}", 24, SOFT, True)
        self.text(d, (PANEL_W - 24, y + 6), "stitches in this row", 14, SOFT, anchor="ra")
        y += 24
        over = s["stitch"] > s["per_row"]
        big_col = RED if over else INK
        # Shared baseline and actual font bounds prevent glyphs touching the bar.
        number, target = str(s["stitch"]), f"/ {s['per_row']}"
        size = 64
        while size > 24 and d.textlength(number, font=self.font(size, True)) + d.textlength(target, font=self.font(29, True)) + 16 > PANEL_W - 44:
            size -= 2
        f = self.font(size, True)
        top = d.textbbox((0, 0), number, font=f, anchor="ls")[1]
        baseline = y + 8 - top
        d.text((x0, baseline), number, font=f, fill=big_col, anchor="ls")
        sw = d.textlength(number, font=f)
        d.text((x0 + sw + 12, baseline), target, font=self.font(29, True), fill=SOFT, anchor="ls")
        bottom = d.textbbox((x0, baseline), number, font=f, anchor="ls")[3]
        y = max(y + 75, bottom + 14)

        # row progress: one segment per stitch, last 3 marked as the row end
        n, done = s["per_row"], s["stitch"]
        bx0, bx1, bh = x0, PANEL_W - 24, 18
        if n <= 60:
            gap = 3 if n <= 30 else 2
            seg = (bx1 - bx0 - gap * (n - 1)) / n
            for i in range(n):
                a = bx0 + i * (seg + gap)
                end_zone = i >= n - 3
                fill = (RED if over else (ORANGE if end_zone else GREEN)) if i < done else (LINE if not end_zone else (232, 216, 184))
                d.rounded_rectangle((a, y, a + seg, y + bh), radius=3, fill=fill)
        else:
            d.rounded_rectangle((bx0, y, bx1, y + bh), radius=9, fill=LINE)
            frac = min(1.0, done / max(1, n))
            d.rounded_rectangle((bx0, y, bx0 + (bx1 - bx0) * frac, y + bh), radius=9, fill=RED if over else GREEN)
        y += bh + 8
        msg, msg_col = s["warning"], (RED if over else ORANGE)
        photo = s.get("photo")
        if not msg and photo:
            n_ph, used = photo
            diff = n_ph - s["per_row"]
            msg = f"Photo: {n_ph} / {s['per_row']} stitches  ·  {'count set' if used else 'not applied'}"
            msg_col = GREEN if diff == 0 else (RED if abs(diff) >= 2 else ORANGE)
        if not msg and not done:
            msg, msg_col = "Row started", SOFT
        if msg:
            self.text(d, (x0, y), msg, 15, msg_col)
        y += 23

        # totals and speed
        def stat(x, label, value, sub=""):
            self.text(d, (x, y), label, 14, SOFT)
            self.text(d, (x, y + 20), value, 28, INK, True)
            if sub:
                self.text(d, (x, y + 50), sub, 13, SOFT, max_width=195)
        stat(x0, "Total stitches", str(s["total"]), f"{s['raw']} detected")
        stat(x0 + 205, "Speed", s["speed"].replace(" st/min", ""),
             "st/min" + (f"  ·  {s['last_row']}" if s["last_row"] else ""))
        y += 65

        # signal meter
        self.text(d, (x0, y), "Finger signal", 14, SOFT)
        self.text(d, (PANEL_W - 24, y), s["fsm"].replace("_", " ").lower(), 14, SOFT, anchor="ra")
        y += 22
        d.rounded_rectangle((bx0, y, bx1, y + 14), radius=7, fill=LINE)
        if s["normalized"] is not None:
            d.rounded_rectangle((bx0, y, bx0 + (bx1 - bx0) * max(0.02, s["normalized"]), y + 14), radius=7,
                                fill=GREEN if s["fsm"] == "ACTIVE" else BLUE)
        for th in (s["low"], s["high"]):
            xx = bx0 + (bx1 - bx0) * th
            d.line((xx, y - 4, xx, y + 18), fill=INK, width=2)
        y += 30

        # RepNet row check
        if s["repnet_on"] or s["check_line"]:
            d.rounded_rectangle((x0, y, PANEL_W - 24, y + 76), radius=10, fill=CARD, outline=LINE)
            kind_col = {"ok": GREEN, "off": RED, "unsure": SOFT, "pending": SOFT}.get(s["check_kind"], SOFT)
            line = s["check_line"] or "Checks each row when you turn"
            head = "RepNet row check"
            extra = ""
            if s["check_line"] and " photo:" in line.split(" | ")[0]:
                parts = line.split(" | ")
                head = parts[0].split(" photo:")[0] + " · photo check"
                main = parts[0].split(" photo: ", 1)[-1]
                extra = "  ·  ".join(p for p in parts[1:] if not p.startswith(("L:", "Y:")))
                line = main
            elif s["check_line"] and line.startswith("Row ") and ": " in line:
                head, line = line.split(": ", 1)[0] + " · RepNet check", line.split(": ", 1)[1]
            elif s["check_line"]:
                head = "Last check"
            main, _, extra2 = line.partition(" (")
            extra = extra or extra2
            main = main.split(" - ")[0]
            if main.startswith("OFF PATTERN?"):          # "counter 15, RepNet 16, pattern 20"
                main, extra = "Off pattern? Check this row", main[len("OFF PATTERN? "):].replace(", ", "  ·  ")
            elif main.startswith("RepNet unsure"):
                main, extra = "RepNet unsure, counter kept", main.split("; ", 1)[-1]
            self.text(d, (x0 + 14, y + 10), head, 14, SOFT, True)
            while d.textlength(main, font=self.font(17, True)) > PANEL_W - 76 and len(main) > 8:
                main = main[:-2]
            self.text(d, (x0 + 14, y + 30), main, 17, kind_col, True)
            if extra:
                extra = extra.rstrip(")")
                if d.textlength(extra, font=self.font(13)) > PANEL_W - 76:
                    while d.textlength(extra + "…", font=self.font(13)) > PANEL_W - 76 and len(extra) > 8:
                        extra = extra[:-1]
                    extra = extra.rstrip(" ·-(") + "…"
                self.text(d, (x0 + 14, y + 54), extra, 13, SOFT)
            y += 76

        # status line
        if s["status_msg"]:
            m = s["status_msg"]
            while d.textlength(m, font=self.font(13)) > PANEL_W - 48 and len(m) > 8:
                m = m[:-2]
            self.text(d, (x0, y), m, 13, SOFT)
        self.text(d, (PANEL_W - 24, H - 29), f"Processing: {s.get('processing_fps', 0):.1f} FPS", 13, INK, True, anchor="ra")

        # keys
        ky = H - 155
        d.line((x0, ky - 12, PANEL_W - 24, ky - 12), fill=LINE, width=1)
        rows = [[("C", "calibrate", None), ("N", "turn", None), ("T", "auto", s["auto"])],
                [("P", "photo", None), ("L", "retake", None), ("Y", "photo rows", None)],
                [("+/-", "fix", None), ("K", "RepNet", s["repnet_on"]), ("S", "sound", s["sound_on"])],
                [("A", "adapt", s["adaptive"]), ("R", "reset", None), ("Q", "quit", None)]]
        for r, items in enumerate(rows):
            for c, (k, lab, on) in enumerate(items):
                self.key(d, x0 + c * 137, ky + r * 27, k, lab, on)
        return np.array(img)[:, :, ::-1]   # RGB -> BGR

    def render(self, frame, s):
        h, w = frame.shape[:2]
        vw = int(w * VIDEO_H / h)
        video = cv2.resize(frame, (vw, VIDEO_H))
        b = self.banner(s)
        if b:
            text, colour = b
            banner_key = (vw, text, colour)
            if banner_key != self._banner_key:
                strip = Image.new("RGB", (vw, 52), colour)
                d = ImageDraw.Draw(strip)
                dark = (0.2126*colour[0]+0.7152*colour[1]+0.0722*colour[2]) > 150
                f = self.font(20, True)
                while d.textlength(text, font=f) > vw - 40 and len(text) > 8:
                    text = text[:-2]
                d.text((20, 13), text, font=f, fill=(20, 20, 20) if dark else (255, 255, 255))
                self._banner_image = np.array(strip)[:, :, ::-1]
                self._banner_key = banner_key
            video[:52] = self._banner_image
            if colour in (YELLOW, RED, BLUE):   # coloured frame around the picture
                cv2.rectangle(video, (0, 0), (vw - 1, VIDEO_H - 1), colour[::-1], 6)
        if not s["hand_visible"] and not s["calibrating"] and s["phase"] == "KNITTING" and not s["not_calibrated"]:
            cv2.rectangle(video, (16, VIDEO_H - 56), (290, VIDEO_H - 16), (26, 159, 255), -1)
            cv2.putText(video, "Hand not detected", (30, VIDEO_H - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
        now = time.monotonic()
        # Refresh expensive text drawing at 10 Hz; important state changes appear immediately.
        key = tuple(s.get(k) for k in ("phase", "calibrating", "not_calibrated", "hand_visible",
                                      "check_kind", "warning", "photo_view", "photo_countdown", "photo_counting"))
        if self._panel_image is None or now - self._panel_time >= 0.1 or key != self._panel_key:
            self._panel_image = self.panel(s, VIDEO_H)
            self._panel_time, self._panel_key = now, key
        canvas = np.hstack([video, self._panel_image])
        scale = min(1.0, self.max_w / canvas.shape[1], self.max_h / canvas.shape[0])
        if scale < 1:
            canvas = cv2.resize(canvas, (max(1, round(canvas.shape[1] * scale)),
                                         max(1, round(canvas.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        return canvas


def screen_limits():
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            rect = wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                return max(320, rect.right - rect.left - 40), max(240, rect.bottom - rect.top - 85)
        except Exception:
            pass
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        dimensions = root.winfo_screenwidth() - 40, root.winfo_screenheight() - 100
        root.destroy()
        return dimensions
    except Exception:
        return 1200, 650


def setup_dialog(profiles, default_camera=0):
    import tkinter as tk
    from tkinter import messagebox, font as tkfont
    from PIL import ImageTk
    root = tk.Tk()
    root.title("KnitCount V5.1 | Your knitting session")
    cream, paper, ink, muted, green, border = "#e7dece", "#fffcf6", "#292520", "#51483c", "#305e40", "#ae9f89"
    root.configure(bg=cream)
    root.resizable(True, True)
    families = set(tkfont.families(root))
    heading = next((f for f in ("Kristen ITC", "Comic Sans MS", "Georgia") if f in families), "TkDefaultFont")
    body = ("Segoe UI", 11)
    result = None
    names = sorted(n for n, p in profiles.items() if isinstance(p, dict) and p.get("hand") in ("Left", "Right") and n != "default")
    choices = [("Saved: " + n, n, "Saved calibration") for n in names] + [("New profile", "+ New profile", "Calibrate once"), ("Default", "Default", "General session")]
    choice = tk.StringVar(value=choices[0][0])
    new_name, length, start, camera = (tk.StringVar(value=x) for x in ("", "20", "0", str(default_camera)))
    # Scrollable layout keeps the start button reachable on small displays.
    canvas = tk.Canvas(root, bg=cream, highlightthickness=0)
    scroll = tk.Scrollbar(root, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y"); canvas.pack(side="left", fill="both", expand=True)
    page = tk.Frame(canvas, bg=cream, padx=24, pady=18)
    window = canvas.create_window((0,0), window=page, anchor="nw")
    page.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
    root.bind("<MouseWheel>", lambda e: canvas.yview_scroll(-int(e.delta/120), "units"))
    logo = Image.new("RGB", (76,76), (231,222,206))
    yarn_icon(ImageDraw.Draw(logo), 7, 7, 62)
    logo_tk = ImageTk.PhotoImage(logo, master=root)
    tk.Label(page, image=logo_tk, bg=cream).pack()
    tk.Label(page, text="KnitCount", bg=cream, fg=ink, font=(heading, 29)).pack()
    tk.Label(page, text="Every stitch counts  ·  Pick up where you left off", bg=cream, fg=muted, font=body).pack(pady=(0,15))
    def section(title):
        f = tk.Frame(page, bg=paper, highlightbackground=border, highlightthickness=1, padx=16, pady=12)
        f.pack(fill="x", pady=(0,12))
        tk.Label(f, text=title, bg=paper, fg=ink, font=(heading, 17)).pack(pady=(0,9))
        return f
    pf = section("Who is knitting today?")
    cards = tk.Frame(pf, bg=paper); cards.pack(fill="x")
    for c in range(3): cards.columnconfigure(c, weight=1, uniform="profiles")
    buttons = []
    def choose(value): choice.set(value)
    for i,(value,label,sub) in enumerate(choices):
        b = tk.Button(cards, text=label+"\n"+sub, font=body, relief="flat", wraplength=165, height=2,
                      command=lambda v=value: choose(v), cursor="hand2", highlightthickness=1)
        b.grid(row=i//3, column=i%3, sticky="nsew", padx=4, pady=4, ipady=6)
        buttons.append((value,b))
    namebox = tk.Frame(pf,bg=paper)
    tk.Label(namebox,text="Your name",bg=paper,fg=ink,font=body).pack(side="left",padx=(0,10))
    tk.Entry(namebox,textvariable=new_name,font=body,relief="solid",bd=1).pack(side="left",fill="x",expand=True)
    hint = tk.Label(pf,bg=paper,fg=muted,font=("Segoe UI",10),wraplength=520); hint.pack(pady=(7,0))
    def changed(*_):
        for v,b in buttons:
            selected = v == choice.get()
            b.configure(bg=green if selected else "#e7dece", fg="white" if selected else ink,
                        activebackground="#416d50", activeforeground="white", highlightbackground=green if selected else border)
        if choice.get()=="New profile": namebox.pack(fill="x",pady=6,before=hint)
        else: namebox.pack_forget()
        hint.configure(text="Saved calibration will load automatically." if choice.get().startswith("Saved: ") else "Calibrate with 8 stitches if no saved profile is available.")
    choice.trace_add("write",changed); changed()
    project = section("Your knitting project")
    fields = tk.Frame(project,bg=paper); fields.pack(fill="x")
    for i,(label,var,sub) in enumerate((("Stitches per row",length,"Pattern width"),("Already knitted",start,"Current row"),("Camera",camera,"Camera index"))):
        fields.columnconfigure(i,weight=1,uniform="fields")
        f=tk.Frame(fields,bg=paper); f.grid(row=0,column=i,sticky="nsew",padx=5)
        tk.Label(f,text=label,bg=paper,fg=ink,font=("Segoe UI",11,"bold")).pack()
        tk.Entry(f,textvariable=var,width=8,justify="center",font=("Segoe UI",19,"bold"),bg="white",fg=ink,relief="solid",bd=1).pack(pady=5)
        tk.Label(f,text=sub,bg=paper,fg=muted,font=("Segoe UI",10)).pack()
    def submit():
        nonlocal result
        try:
            n,k,c=int(length.get()),int(start.get()),int(camera.get())
            if n<=0 or not 0<=k<=n or c<0: raise ValueError
        except ValueError:
            messagebox.showerror("Invalid settings","Enter a positive row length, starting stitches from 0 to row length, and a nonnegative camera index.",parent=root); return
        sel=choice.get()
        person=new_name.get().strip() if sel=="New profile" else ("default" if sel=="Default" else sel[7:])
        if not person or (sel=="New profile" and person.casefold() in {x.casefold() for x in [*profiles,"default"]}):
            messagebox.showerror("Profile name","Enter a new, unique profile name.",parent=root); return
        result=person,n,k,c; root.destroy()
    tk.Button(page,text="Start knitting",command=submit,bg=green,fg="white",activebackground="#416d50",activeforeground="white",font=("Segoe UI",14,"bold"),relief="flat",cursor="hand2",pady=10).pack(fill="x")
    tk.Button(page,text="Cancel",command=root.destroy,bg=cream,fg=muted,relief="flat",font=body).pack(pady=4)
    root.bind("<Return>",lambda _:submit())
    root.update_idletasks()
    w=min(650,root.winfo_screenwidth()-40); h=min(page.winfo_reqheight()+12,root.winfo_screenheight()-100)
    root.geometry(f"{w}x{h}+{max(0,(root.winfo_screenwidth()-w)//2)}+{max(0,(root.winfo_screenheight()-h)//2)}")
    root.mainloop(); return result
