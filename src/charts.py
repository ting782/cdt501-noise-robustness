"""Minimal Pillow charting: line panels with error bars, legend, log axes.

No matplotlib is available in this environment, so the figures for both reports
are drawn directly. Each figure is a stack of one or two panels on a white
background, sized to be inserted at 6.5 in wide (about 240 dpi).
"""

from __future__ import annotations

import math
import os

from PIL import Image, ImageDraw, ImageFont

FONT_DIR = r"C:\Windows\Fonts"
GREY = (110, 110, 110)
LIGHT = (225, 225, 225)
BLACK = (25, 25, 25)

# Switched by the Chinese report builders to a CJK-capable family.
FONT_FAMILY = {"regular": "arial.ttf", "bold": "arialbd.ttf"}


def use_cjk_fonts():
    FONT_FAMILY["regular"] = "msyh.ttc"
    FONT_FAMILY["bold"] = "msyhbd.ttc"


def _font(size, bold=False):
    name = FONT_FAMILY["bold" if bold else "regular"]
    path = os.path.join(FONT_DIR, name)
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def _nice_step(span, target=6):
    if span <= 0:
        return 1.0
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def _ticks(lo, hi, target=6):
    step = _nice_step(hi - lo, target)
    start = math.ceil(lo / step) * step
    out = []
    v = start
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out


class Panel:
    """A plotting area in pixel coordinates."""

    def __init__(self, draw, box, xlim, ylim, logx=False, logy=False):
        self.d = draw
        self.x0, self.y0, self.x1, self.y1 = box
        self.xlim = xlim
        self.ylim = ylim
        self.logx = logx
        self.logy = logy

    def px(self, x):
        if self.logx:
            a, b = math.log10(self.xlim[0]), math.log10(self.xlim[1])
            return self.x0 + (math.log10(x) - a) / (b - a) * (self.x1 - self.x0)
        a, b = self.xlim
        return self.x0 + (x - a) / (b - a) * (self.x1 - self.x0)

    def py(self, y):
        if self.logy:
            a, b = math.log10(self.ylim[0]), math.log10(self.ylim[1])
            return self.y1 - (math.log10(y) - a) / (b - a) * (self.y1 - self.y0)
        a, b = self.ylim
        return self.y1 - (y - a) / (b - a) * (self.y1 - self.y0)

    def frame(self, xlabel, ylabel, xticks=None, yticks=None, xfmt="{}", yfmt="{}"):
        d = self.d
        d.rectangle([self.x0, self.y0, self.x1, self.y1], outline=BLACK, width=2)
        f_tick = _font(19)
        f_lab = _font(21)
        xt = xticks if xticks is not None else _ticks(*self.xlim)
        yt = yticks if yticks is not None else _ticks(*self.ylim)
        for v in xt:
            x = self.px(v)
            d.line([x, self.y1, x, self.y1 + 9], fill=BLACK, width=2)
            s = xfmt.format(v)
            w = d.textlength(s, font=f_tick)
            d.text((x - w / 2, self.y1 + 14), s, font=f_tick, fill=BLACK)
        for v in yt:
            y = self.py(v)
            d.line([self.x0 - 9, y, self.x0, y], fill=BLACK, width=2)
            s = yfmt.format(v)
            w = d.textlength(s, font=f_tick)
            d.text((self.x0 - 15 - w, y - 11), s, font=f_tick, fill=BLACK)
        # axis labels
        w = d.textlength(xlabel, font=f_lab)
        d.text(((self.x0 + self.x1) / 2 - w / 2, self.y1 + 48), xlabel, font=f_lab, fill=BLACK)
        tw = int(d.textlength(ylabel, font=f_lab)) + 6
        tmp = Image.new("RGB", (tw, 34), "white")
        ImageDraw.Draw(tmp).text((2, 2), ylabel, font=f_lab, fill=BLACK)
        rot = tmp.rotate(90, expand=True)
        self._img.paste(rot, (self.x0 - 82, int((self.y0 + self.y1) / 2 - tw / 2)))

    def grid(self, yvals=None):
        for v in (yvals if yvals is not None else _ticks(*self.ylim)):
            y = self.py(v)
            for x in range(int(self.x0), int(self.x1), 12):
                self.d.line([x, y, x + 6, y], fill=LIGHT, width=1)

    def series(self, xs, ys, colour, marker="o", err=None, label=None, dash=False,
               width=3, msize=7):
        pts = [(self.px(x), self.py(y)) for x, y in zip(xs, ys)]
        if err is not None:
            for (x, y), e in zip(pts, err):
                if e is None or not (e == e):
                    continue
                self.d.line([x, y - self._yscale(e), x, y + self._yscale(e)],
                            fill=colour, width=2)
                self.d.line([x - 5, y - self._yscale(e), x + 5, y - self._yscale(e)],
                            fill=colour, width=2)
                self.d.line([x - 5, y + self._yscale(e), x + 5, y + self._yscale(e)],
                            fill=colour, width=2)
        for i in range(len(pts) - 1):
            if dash:
                self._dashed(pts[i], pts[i + 1], colour, width)
            else:
                self.d.line([pts[i], pts[i + 1]], fill=colour, width=width, joint="curve")
        for x, y in pts:
            if marker == "o":
                self.d.ellipse([x - msize, y - msize, x + msize, y + msize],
                               fill="white", outline=colour, width=3)
            elif marker == "s":
                self.d.rectangle([x - msize, y - msize, x + msize, y + msize],
                                 fill="white", outline=colour, width=3)
            elif marker == "^":
                self.d.polygon([(x, y - msize - 1), (x - msize, y + msize),
                                (x + msize, y + msize)], fill="white", outline=colour)
            elif marker == "d":
                self.d.polygon([(x, y - msize), (x + msize, y), (x, y + msize),
                                (x - msize, y)], fill="white", outline=colour)

    def _yscale(self, e):
        return abs(self.py(1.0) - self.py(1.0 + e))

    def _dashed(self, p0, p1, colour, width, on=9, off=7):
        x0, y0 = p0
        x1, y1 = p1
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1:
            return
        n = max(1, int(dist // (on + off)))
        for i in range(n + 1):
            a = i * (on + off) / dist
            b = min(1.0, (i * (on + off) + on) / dist)
            self.d.line([x0 + (x1 - x0) * a, y0 + (y1 - y0) * a,
                         x0 + (x1 - x0) * b, y0 + (y1 - y0) * b], fill=colour, width=width)

    def hline(self, y, colour=GREY, label=None):
        yy = self.py(y)
        self._dashed((self.x0, yy), (self.x1, yy), colour, 2)
        if label:
            f = _font(17)
            self.d.text((self.x0 + 8, yy - 22), label, font=f, fill=colour)

    def band(self, lo, hi, colour=(235, 235, 235)):
        y1, y2 = self.py(hi), self.py(lo)
        self.d.rectangle([self.x0, y1, self.x1, y2], fill=colour)
        self.d.rectangle([self.x0, self.y0, self.x1, self.y1], outline=BLACK, width=2)


def _legend_size(draw, entries):
    f = _font(18)
    pad = 10
    widths = [draw.textlength(name, font=f) + 46 for name, _, _, _ in entries]
    return max(widths) + 2 * pad, len(entries) * 30 + 2 * pad - 8


def _legend(draw, box, entries, anchor):
    f = _font(18)
    pad = 10
    widths = [draw.textlength(name, font=f) + 46 for name, _, _, _ in entries]
    box_w = max(widths) + 2 * pad
    box_h = len(entries) * 30 + 2 * pad - 8
    x, y = anchor
    draw.rectangle([x, y, x + box_w, y + box_h], fill="white", outline=(160, 160, 160), width=2)
    for i, (name, colour, marker, dash) in enumerate(entries):
        yy = y + pad + i * 30
        if dash:
            for xx in range(int(x + pad), int(x + pad + 34), 12):
                draw.line([xx, yy + 7, xx + 7, yy + 7], fill=colour, width=3)
        else:
            draw.line([x + pad, yy + 7, x + pad + 34, yy + 7], fill=colour, width=3)
        if marker == "o":
            draw.ellipse([x + pad + 12, yy + 2, x + pad + 22, yy + 12], fill="white",
                         outline=colour, width=3)
        elif marker == "s":
            draw.rectangle([x + pad + 12, yy + 2, x + pad + 22, yy + 12], fill="white",
                           outline=colour, width=3)
        elif marker == "^":
            draw.polygon([(x + pad + 17, yy), (x + pad + 11, yy + 13), (x + pad + 23, yy + 13)],
                         fill="white", outline=colour)
        elif marker == "d":
            draw.polygon([(x + pad + 17, yy), (x + pad + 23, yy + 7), (x + pad + 17, yy + 14),
                          (x + pad + 11, yy + 7)], fill="white", outline=colour)
        draw.text((x + pad + 40, yy - 4), name, font=f, fill=BLACK)
    return box_w, box_h


def figure(path, panels, size=(1500, 560), gap=86):
    """panels: list of dicts with keys box_fraction, xlim, ylim, draw_fn, ..."""
    total_h = sum(p["h"] for p in panels) + gap * (len(panels) - 1)
    img = Image.new("RGB", (size[0], total_h + 96), "white")
    draw = ImageDraw.Draw(img)
    y = 10
    for p in panels:
        box = (150, y + 34, size[0] - 40, y + p["h"])
        pan = Panel(draw, box, p["xlim"], p["ylim"], p.get("logx", False), p.get("logy", False))
        pan._img = img
        if p.get("band"):
            pan.band(*p["band"])
        pan.grid(p.get("yticks"))
        pan.frame(p["xlabel"], p["ylabel"], p.get("xticks"), p.get("yticks"),
                  p.get("xfmt", "{}"), p.get("yfmt", "{}"))
        for s in p["series"]:
            pan.series(s["xs"], s["ys"], s["colour"], s.get("marker", "o"),
                       s.get("err"), dash=s.get("dash", False))
        if p.get("zero"):
            pan.hline(0.0, (150, 150, 150))
        if p.get("ann"):
            for (x, yy, text) in p["ann"]:
                draw.text((x, yy), text, font=_font(18), fill=GREY)
        if p.get("legend"):
            lw, lh = _legend_size(draw, p["legend"])
            pos = p.get("legend_pos", "tl")
            if pos == "tr":
                anchor = (box[2] - lw - 16, y + 46)
            elif pos == "bl":
                anchor = (box[0] + 22, box[3] - lh - 14)
            else:
                anchor = (box[0] + 22, y + 46)
            _legend(draw, box, p["legend"], anchor)
        if p.get("tag"):
            draw.text((150, y + 4), p["tag"], font=_font(21, bold=True), fill=BLACK)
        y += p["h"] + gap
    img.save(path)
    return path
