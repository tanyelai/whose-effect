"""Shared drawing kit for the paper's figures: hand-built SVG at print size, rendered to PDF by headless Chrome.

Colour roles (the same in every figure; tones after Paul Tol's palettes for scientific figures, colour-blind safe):
  net  sapphire   the network itself: its own interchange, the reference
  das  orange     what a trained objective reports beyond it (DAS and other learned directions)
  off  vermilion  off-route: an effect where the network's own interchange carries almost nothing
  nat  teal       natural directions read from the representation (mean difference, probe)
  unt  violet     untrained directions built from natural ones (the bisector, the readout gradient)
  grays           T, the input's whole effect (dark), axes and absent cells (light)
Type: Avenir Next for labels, Iowan Old Style italic for readings. Units are points at final print size (the paper's text
width is 397 pt), so a 7 pt label prints at 7 pt.
"""
import html
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

C = dict(ink="#1E1E1E", net="#2E5EAA", netl="#D7E2F3", das="#E07A1F", dasl="#FBE4CF", off="#C8372D", offl="#F6D8D5",
         nat="#2A9D8F", unt="#7B5EA7", tgray="#4D4D4D", gray="#9C9C9C", muted="#666666",
         line="#D9D9D9", soft="#ECECEC", paper="#FFFFFF", faint="#F6F6F6")
C.update(grayl="#C4C4C4")   # marks outside a claim's condition
SANS = "Avenir Next, Avenir, Helvetica Neue, Apple Symbols, sans-serif"   # Apple Symbols: the arrows Avenir lacks, as TrueType
SERIF = "Iowan Old Style, Charter, Georgia, serif"
CHROME = os.environ.get("CHROME") or next((c for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                                                     shutil.which("google-chrome"), shutil.which("chromium"),
                                                     shutil.which("chromium-browser")) if c and os.path.exists(c)), None)
TEXTW = 397.0                       # the paper's text width: one column, 5.5 in (397.48 pt)
HALFW, SIXW = 190.8, 238.5          # the appendix's 0.48 and 0.6 \textwidth floats, so those figures print at design size too
# One mark size for the scatters, at print size (in a 74 pt wide panel, discs of 2.6 pt would merge into a solid band):
# a disc of radius r and opacity op; the ring around a disc; the stroke of squared-error DAS's open square.
MK = dict(r=0.85, op=0.45, ring=1.5, ring_w=0.55, sq_w=0.4)
# One type scale for every figure, in points at print size (figures are designed at the width they print at, so no scaling):
# panel letter, panel title, subtitle, axis label, tick label, annotation: four sizes in all, the same in every figure.
# render() refuses any other size, and any text below MIN_FONT.
FS = dict(letter=9.0, title=8.0, sub=6.4, axis=6.4, tick=6.0, note=6.0)
SIZES = sorted(set(FS.values()))      # the only sizes a figure prints: 6, 6.4, 8 and 9 pt
MIN_FONT = 6.0
# small counts are spelled out in labels, as in the text
WORD = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven",
        12: "twelve", 13: "thirteen", 14: "fourteen"}


def esc(s):
    return html.escape(s, quote=False)


_FACES = {}


def _face(weight):
    from PIL import ImageFont
    idx = {400: 7, 500: 5, 600: 2, 700: 0}[weight]
    if idx not in _FACES:
        _FACES[idx] = ImageFont.truetype("/System/Library/Fonts/Avenir Next.ttc", 100, index=idx)
    return _FACES[idx]


def tw(s, size=7, weight=400):
    """The printed width of s in points, measured in the figures' font (Avenir Next; faces as Chrome maps the weights), so
    that text placed beside text does not collide. Needs PIL; the figures that place text by measure use it."""
    return _face(weight).getlength(s) * size / 100.0


# The current version's figures (each script's --current) follow one system: no titles or subtitles inside a figure (the caption
# states the finding and describes each panel), a bold lowercase letter at the top left of each panel or step (letter), short
# labels in the paper's vocabulary; a figure of several panels on cards (CARD, cards), a single panel fitted to MARGIN points
# above its highest mark and below its lowest (render's fit). Without --current every script draws arXiv v1's figure, unchanged.
MARGIN = 4.0
CURRENT = "--current" in sys.argv[1:]


def letter(x, y, s):
    """A panel's or step's letter in the current version: bold lowercase, the same size and weight in every figure."""
    return T(x, y, s, FS["letter"], weight=700)


# Panel cards (current version): in a figure of several panels (or steps), each sits on its own card: one tint, radius, gap and inner
# padding in every figure, the letter inside at the card's top left, always at the same offset. A script wraps each panel's
# drawing in pstart(key) ... pend() and gives render the rows of cards; render measures each panel's ink, sizes the cards to it
# (equal heights along a row, widths after the content) and centres each panel in its card. What is painted only to mask
# something (a label's halo, a white under-stroke, an open mark's inside) paints BG, the card's tint, so it shows no white patch.
CARD = dict(fill="#F3F3F0", r=3.0, gap=6.0, pad=6.0)
LETTER_AT = (CARD["pad"], CARD["pad"] + 6.6)                               # the letter's baseline: its ascender at the padding
BG = CARD["fill"] if CURRENT else C["paper"]

# The network's language (current version), one in every figure that draws it (Figure 2's): a state is a dot; a path a thin grey line (the
# residual stream a little stronger than attention); a patched state a filled dot in the colour of what set it (blue whole-state
# patching, orange DAS); a state that only the patch feeds a ring in that colour on its light tint, one the patch reaches but the
# base run also feeds a dashed ring; the source run's states light, ringed; the patch itself a line with a filled head, in the
# method's colour, from the source state into the patched one.
NODE = dict(r=2.3, ring=0.7, base_ring=0.6, dash="1.1 0.9", stub=2.0)
PATCH = dict(w=1.1, head=3.6)
PATH = dict(res=(C["gray"], 0.6), att=(C["grayl"], 0.4))
METHOD = dict(net=(C["net"], C["netl"]), das=(C["das"], C["dasl"]), ink=(C["ink"], C["paper"]))


def state(cx, cy, kind="base", method="net", r=None):
    """A state: kind base (white, grey ring), patched (filled), source or became (light, ringed), reached (white, dashed ring),
    the colour the method's (net, das; ink for a cell patched both ways)."""
    col, light = METHOD[method]
    fill, stroke, w_, dash = {"base": (C["paper"], C["gray"], NODE["base_ring"], None), "patched": (col, None, 0, None),
                              "source": (light, col, NODE["ring"], None), "became": (light, col, NODE["ring"], None),
                              "reached": (C["paper"], col, NODE["ring"], NODE["dash"])}[kind]
    a = f' stroke="{stroke}" stroke-width="{w_}"' if stroke else ""
    a += f' stroke-dasharray="{dash}"' if dash else ""
    return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r or NODE["r"]}" fill="{fill}"{a}/>'


def path(x1, y1, x2, y2, residual=True, trim=True, col=None):
    """A path between two states: a thin grey line, from ring to ring (col: a path that carries a patch, in its colour)."""
    import math as _m
    n_ = _m.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / n_, (y2 - y1) / n_
    t_ = NODE["r"] + 0.4 if trim else 0.0
    c_, w_ = PATH["res" if residual else "att"]
    return L(x1 + ux * t_, y1 + uy * t_, x2 - ux * t_, y2 - uy * t_, col or c_, w_)


def patch_markers():
    """The patch's filled heads, one per method colour (marker ids p_net, p_das): put once in a figure's defs."""
    return arrows(("p_net", C["net"]), ("p_das", C["das"]), size=PATCH["head"])


def patch(x1, y1, x2, y2, method="net", into=True):
    """The patch: a line in the method's colour with a filled head, from (x1, y1) to (x2, y2); into: it stops at the ring of a
    state centred at (x2, y2)."""
    import math as _m
    n_ = _m.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / n_, (y2 - y1) / n_
    t_ = NODE["r"] + 1.0 if into else 0.0
    return L(x1, y1, x2 - ux * t_, y2 - uy * t_, METHOD[method][0], PATCH["w"], marker=f"p_{method}")


def patch_path(d, method="net"):
    """The patch along a routed path d (an SVG path's data), its head at the end."""
    return P(d, METHOD[method][0], PATCH["w"], marker=f"p_{method}")


def stub(cx, cy, method="net"):
    """A stub: the source run's state, small, just outside a graph, where a patch starts."""
    return state(cx, cy, "source", method, r=NODE["stub"])


def pstart(key):
    """Opens panel `key`'s drawing (current version; in v1 nothing)."""
    return f'<g data-panel="{key}">' if CURRENT else ""


def pend():
    return "</g>" if CURRENT else ""


def _panels(body):
    """Split a body into its panel groups (key -> svg, in order) and the rest, which may hold only <defs>."""
    import re
    groups, rest, i = {}, "", 0
    for m in re.finditer(r'<g data-panel="(\w+)">', body):
        if m.start() < i:
            raise ValueError("panels nest")
        rest += body[i:m.start()]
        depth, j = 1, m.end()
        while depth:
            o_ = re.compile(r"<g[\s>]").search(body, j); c_ = body.find("</g>", j)
            if o_ and o_.start() < c_:
                depth += 1; j = o_.end()
            else:
                depth -= 1; j = c_ + 4
        groups[m.group(1)] = body[m.end():j - 4]; i = j
    rest += body[i:]
    defs = "".join(re.findall(r"<defs>.*?</defs>", rest, re.S))
    assert not re.sub(r"<defs>.*?</defs>", "", rest, flags=re.S).strip(), "drawing outside every panel"
    return groups, defs


def _ink(name, w, h, bodies):
    """Each body printed alone on a w x h page; its ink (any pixel not white) at 300 dpi, as a boolean array."""
    import fitz
    import numpy as np
    pages = "".join(f'<div style="width:{w}pt;height:{h}pt;overflow:hidden;page-break-after:always">'
                    f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}pt" height="{h}pt" viewBox="0 0 {w} {h}" '
                    f'font-family="{SANS}">{b_}</svg></div>' for b_ in bodies)
    hp = PREVIEW / f"{name}.measure.html"; pdf = PREVIEW / f"{name}.measure.pdf"
    hp.write_text(f'<!doctype html><html><head><meta charset="utf-8"><style>@page{{size:{w}pt {h}pt;margin:0}}html,body{{margin:0;'
                  f'padding:0;background:#fff}}svg{{display:block}}</style></head><body>{pages}</body></html>')
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--hide-scrollbars",
                    f"--print-to-pdf={pdf}", f"file://{hp}"], check=True, capture_output=True)
    d, out = fitz.open(pdf), []
    for k in range(len(bodies)):
        pm = d[k].get_pixmap(dpi=300)
        out.append(np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, pm.n)[:, :, :3].min(axis=2) < 250)
    return out


def cards(name, w, h, body, rows, vlink=(), hlink=(), grid=False, right=False, overlay=None, shared=(), below_letter=()):
    """Lay the panels of `body` out on cards, row by row (rows: lists of panel keys), across the full width w. Each panel's ink
    is measured; a card is as tall as its row's tallest panel plus the padding, and the row's width goes to the cards in
    proportion to their panels' widths (grid: one width per column, the same in every row); a key starting with "_" is a card
    with no letter (a key shared by the panels). A panel is centred in its card;
    panels in a vlink set share one vertical shift (they plot one axis at one height), panels in an hlink set one horizontal
    shift. A panel whose ink would meet the letter moves down, under the letter's baseline (right=True: right instead, where
    its card has room), so that no label reads as the letter's line. overlay(pos), if given, draws over the cards what joins
    them (a line through a gap), from each card's place: pos[key] = dict(x, y, w, h, dx, dy), dx and dy the panel's shift.
    shared: reference lines that two adjacent cards share at one height (a zero line, T, a predicted top), each drawn once,
    under the panels, from x0 in the left panel's drawing to x1 in the right one's, through the gap: dict(left, right, y, x0,
    x1, stroke, w, dash); the two panels must share their vertical shift (vlink), so the line is level. below_letter: panels
    whose drawing starts under the letter's line even where nothing touches the letter (a list whose first row would read
    as its line). Prints each card's empty
    margins beyond the padding, as shares of its width and height, before (the panels where the script drew them, within their
    row's band) and after. Returns the new body and its height."""
    import numpy as np
    pad, gap, px = CARD["pad"], CARD["gap"], 300 / 72
    groups, defs = _panels(body)
    keys = [k for row in rows for k in row]
    assert sorted(keys) == sorted(groups), (keys, list(groups))
    masks = dict(zip(keys, _ink(name, w, h, [defs + groups[k] for k in keys])))
    bb = {}
    for k, m in masks.items():
        r_, c_ = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
        assert r_[0] > 0 and r_[-1] < m.shape[0] - 1, f"{name}: panel {k} reaches the measuring page's edge"
        bb[k] = (c_[0] / px, r_[0] / px, (c_[-1] + 1) / px, (r_[-1] + 1) / px)
    print(f"{name}: empty margins beyond the padding (left, right, top, bottom; share of the card's width or height)")
    print("  before (where the script drew each panel, in its row's band):")
    for row in rows:
        top, bot = min(bb[k][1] for k in row), max(bb[k][3] for k in row)
        for i, k in enumerate(row):
            nxt = bb[row[i + 1]][0] if i + 1 < len(row) else w
            cw_ = nxt - bb[k][0]
            print(f"    {k}: right {(nxt - bb[k][2]) / cw_:.0%}  top {(bb[k][1] - top) / (bot - top):.0%}  "
                  f"bottom {(bot - bb[k][3]) / (bot - top):.0%}")
    sets = lambda links: {k: tuple(s_) for s_ in links for k in s_}  # noqa: E731
    vset, hset = sets(vlink), sets(hlink)
    span = lambda ks, a, b_: (min(bb[k][a] for k in ks), max(bb[k][b_] for k in ks))  # noqa: E731
    xs = lambda k: span(hset.get(k, (k,)), 0, 2)  # noqa: E731                 the ink's x range (of the set)
    ys = lambda k: span(vset.get(k, (k,)), 1, 3)  # noqa: E731
    # widths
    if grid:
        ncol = len(rows[0]); assert all(len(r) == ncol for r in rows)
        need = [max(xs(r[j])[1] - xs(r[j])[0] for r in rows) + 2 * pad for j in range(ncol)]
        extra = w - gap * (ncol - 1) - sum(need)
        assert extra >= 0, f"{name}: the columns need {sum(need) + gap * (ncol - 1):.1f} pt of {w}"
        cwid = [n_ + extra * n_ / sum(need) for n_ in need]
        widths = {r[j]: cwid[j] for r in rows for j in range(ncol)}
    else:
        widths = {}
        for row in rows:
            need = [xs(k)[1] - xs(k)[0] + 2 * pad for k in row]
            extra = w - gap * (len(row) - 1) - sum(need)
            assert extra >= 0, f"{name}: row {row} needs {sum(need) + gap * (len(row) - 1):.1f} pt of {w}: {[(k, round(xs(k)[0], 1), round(xs(k)[1], 1)) for k in row]}"
            widths.update({k: n_ + extra * n_ / sum(need) for k, n_ in zip(row, need)})
    cx = {}
    for row in rows:
        x = 0.0
        for k in row:
            cx[k] = x; x += widths[k] + gap
    dx = {k: cx[k] + (widths[k] - (xs(k)[1] - xs(k)[0])) / 2 - xs(k)[0] for k in keys}
    lw = {k: tw(k, FS["letter"], 700) for k in keys}
    CLX, CLY = 8.0, 3.6                                                       # the letter's clearance from any ink: beside it, and under
    #                                                                           its baseline (its text box's 0.18 em, then 2 pt)
    down = {k: (LETTER_AT[1] + CLY - pad if k in below_letter else 0.0) for k in keys}   # below_letter: the panel starts under it
    for _ in range(6):
        cy, rh, y = {}, {}, 0.0
        for row in rows:
            rh_ = max(ys(k)[1] - ys(k)[0] + pad + max(pad, pad + down[k]) for k in row)
            for k in row:
                cy[k] = y; rh[k] = rh_
            y += rh_ + gap
        H = y - gap
        dy = {}
        for k in keys:
            hk = ys(k)[1] - ys(k)[0]
            dy[k] = cy[k] + max(pad + down[k], (rh[k] - hk) / 2) - ys(k)[0]
        for s_ in vlink:                                                     # one shift for a linked set: the lowest any needs
            m_ = max(dy[k] - cy[k] for k in s_)
            for k in s_:
                dy[k] = cy[k] + m_
        moved = False
        for k in keys:                                                       # the letter's box, in the panel's own coordinates
            if k.startswith("_"):                                            # a card with no letter (a key)
                continue
            x0_, x1_ = cx[k] + pad - 1.0 - dx[k], cx[k] + pad + lw[k] + CLX - dx[k]
            y0_, y1_ = cy[k] + pad - 1.0 - dy[k], cy[k] + LETTER_AT[1] + CLY - dy[k]
            m = masks[k]
            sub = m[max(0, int(y0_ * px)):max(0, int(np.ceil(y1_ * px))), max(0, int(x0_ * px)):max(0, int(np.ceil(x1_ * px)))]
            if not sub.any():
                continue
            band_c = m[:, max(0, int(x0_ * px)):max(0, int(np.ceil(x1_ * px)))]   # ink under the letter's columns
            top_ink = np.flatnonzero(band_c.any(axis=1))
            need_dn = y1_ - top_ink[top_ink / px > y0_ - 0.01][0] / px if len(top_ink) else 0.0
            band_r = m[max(0, int(y0_ * px)):max(0, int(np.ceil(y1_ * px))), :]
            left_ink = np.flatnonzero(band_r.any(axis=0))
            need_rt = x1_ - left_ink[left_ink / px > x0_ - 0.01][0] / px if len(left_ink) else 0.0
            room = cx[k] + widths[k] - pad - (xs(k)[1] + dx[k])
            if right and need_rt <= room and need_rt <= need_dn:
                dx[k] += need_rt + 0.3
            else:
                for k2 in vset.get(k, (k,)):
                    down[k2] = max(down[k2], dy[k] - cy[k] + ys(k)[0] - pad + need_dn + 0.3)   # the ink's top, below the letter
            moved = True
        if not moved:
            break
    else:
        raise AssertionError(f"{name}: the letters' room did not settle")
    out = defs + "".join(R(cx[k], cy[k], widths[k], rh[k], CARD["fill"], r=CARD["r"]) for k in keys)
    for ln in shared:                                                        # a reference line two cards share, through their gap
        a_, b_ = ln["left"], ln["right"]
        assert abs(dy[a_] - dy[b_]) < 0.01, f"{name}: a shared line across cards at different heights ({a_}, {b_})"
        out += L(ln["x0"] + dx[a_], ln["y"] + dy[a_], ln["x1"] + dx[b_], ln["y"] + dy[b_], ln["stroke"], ln["w"], dash=ln.get("dash"))
    print("  after (on cards):")
    worst = 0.0
    for k in keys:
        out += letter(cx[k] + LETTER_AT[0], cy[k] + LETTER_AT[1], k) if not k.startswith("_") else ""
        out += f'<g transform="translate({dx[k]:.2f},{dy[k]:.2f})">{groups[k]}</g>'
        x0, y0, x1, y1 = bb[k][0] + dx[k], bb[k][1] + dy[k], bb[k][2] + dx[k], bb[k][3] + dy[k]
        mg = ((x0 - cx[k] - pad) / widths[k], (cx[k] + widths[k] - pad - x1) / widths[k],
              (y0 - cy[k] - pad) / rh[k], (cy[k] + rh[k] - pad - y1) / rh[k])
        worst = max(worst, *mg)
        print(f"    {k}: card {widths[k]:.1f} x {rh[k]:.1f}  left {mg[0]:.0%}  right {mg[1]:.0%}  top {mg[2]:.0%}  bottom {mg[3]:.0%}")
    print(f"  largest margin {worst:.0%}; height {H:.1f}")
    if overlay:
        out += overlay({k: dict(x=cx[k], y=cy[k], w=widths[k], h=rh[k], dx=dx[k], dy=dy[k]) for k in keys})
    return out, H


def T(x, y, s, size=7, fill=None, anchor="start", weight=400, serif=False, italic=False, ls=None, raw=False, op=None,
      rotate=None):
    a = f' font-family="{SERIF}"' if serif else ""
    a += ' font-style="italic"' if italic else ""
    a += f' letter-spacing="{ls}"' if ls else ""
    a += f' opacity="{op}"' if op is not None else ""
    a += f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill or C["ink"]}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{a}>{s if raw else esc(s)}</text>')


def L(x1, y1, x2, y2, stroke=None, w=0.8, dash=None, cap="round", op=None, marker=None, marker_start=None):
    a = f' stroke-dasharray="{dash}"' if dash else ""
    a += f' opacity="{op}"' if op is not None else ""
    a += f' marker-end="url(#{marker})"' if marker else ""
    a += f' marker-start="url(#{marker_start})"' if marker_start else ""
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke or C["ink"]}" '
            f'stroke-width="{w}" stroke-linecap="{cap}"{a}/>')


def P(d, stroke=None, w=0.8, fill="none", dash=None, marker=None, op=None):
    a = f' stroke-dasharray="{dash}"' if dash else ""
    a += f' marker-end="url(#{marker})"' if marker else ""
    a += f' opacity="{op}"' if op is not None else ""
    return (f'<path d="{d}" fill="{fill}" stroke="{stroke or C["ink"]}" stroke-width="{w}" stroke-linecap="round" '
            f'stroke-linejoin="round"{a}/>')


def R(x, y, w, h, fill, r=1.5, stroke=None, sw=0.8, dash=None, op=None):
    a = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    a += f' stroke-dasharray="{dash}"' if dash else ""
    a += f' opacity="{op}"' if op is not None else ""
    if h < 0:
        y, h = y + h, -h
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{max(h, 0):.2f}" rx="{r}" fill="{fill}"{a}/>'


def circ(x, y, r, fill="none", stroke=None, sw=0.8):
    s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}"{s}/>'


def arrows(*named, size=5):
    out = "<defs>"
    for name, col in named:
        out += (f'<marker id="{name}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="{size}" markerHeight="{size}" '
                f'markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>')
    return out + "</defs>"


def head(x, letter, title, subs=(), y=9.0, sub_col=None):
    """A panel head: the letter, a title stating the finding, and at most two muted subtitle lines carrying the counts, at
    y + 8.6 and y + 16.0."""
    assert len(subs) <= 2, "at most two subtitle lines; the rest goes to the caption"
    off = 9.5 if letter else 0
    s = (T(x, y, letter, FS["letter"], weight=700) if letter else "") + T(x + off, y, title, FS["title"], weight=600)
    return s + "".join(T(x + off, y + 8.6 + 7.4 * k, t, FS["sub"], sub_col or C["muted"]) for k, t in enumerate(subs))


def key(rows, xs, y, pitch=7.6):
    """A key next to the marks it explains: rows of (mark, width, text) items, item c of every row starting at xs[c] so the
    rows align. mark(x, cy) draws the mark as in the plot, from x to x + width, centred on cy (2 pt above the baseline); the
    text follows, 6 pt muted regular."""
    out = ""
    for r, row in enumerate(rows):
        yy = y + r * pitch
        for kx, (mark, w, txt) in zip(xs, row):
            out += mark(kx, yy - 2.0) + T(kx + w + 2.5, yy, txt, FS["note"], C["muted"])
    return out


def kdisc(col, r=1.5, op=0.8):
    """Key mark: a disc (a scatter's point)."""
    return lambda x, cy: f'<circle cx="{x + r:.2f}" cy="{cy:.2f}" r="{r}" fill="{col}" fill-opacity="{op}"/>'


def kring(col, r=1.6, sw=0.6, fill="none"):
    """Key mark: an open circle or a ring."""
    return lambda x, cy: f'<circle cx="{x + r:.2f}" cy="{cy:.2f}" r="{r}" fill="{fill}" stroke="{col}" stroke-width="{sw}"/>'


def kswatch(col, w=8.0, h=4.0, stroke=None):
    """Key mark: a filled swatch (a bar, a band, a cell)."""
    return lambda x, cy: R(x, cy - h / 2, w, h, col, r=0.4, stroke=stroke, sw=0.6)


def kline(col, w=8.0, sw=0.8, dash=None):
    """Key mark: a line (a top: dark grey dashed; a reference: solid)."""
    return lambda x, cy: L(x, cy, x + w, cy, col, sw, dash=dash)


def logscale(lo, hi, a0, a1):
    """Map [lo, hi] on a log scale to [a0, a1]; values outside are clamped to the edge."""
    l0, l1 = math.log10(lo), math.log10(hi)
    return lambda v: a0 + (math.log10(min(max(v, lo), hi)) - l0) / (l1 - l0) * (a1 - a0)


def linscale(lo, hi, a0, a1):
    return lambda v: a0 + (min(max(v, lo), hi) - lo) / (hi - lo) * (a1 - a0)


def xaxis(x0, x1, y, X, ticks, title=None, sub=None, color=None):
    """A light baseline from x0 to x1 at y, tick labels (value, text) below it, then an axis title and an optional second line."""
    s = L(x0, y, x1, y, C["line"], 0.6)
    for v, t in ticks:
        s += T(X(v), y + 7.6, t, FS["tick"], C["gray"], anchor="middle")
    if title:
        s += T((x0 + x1) / 2, y + 16.2, title, FS["axis"], color or C["muted"], anchor="middle", weight=600 if color else 400)
    if sub:
        s += T((x0 + x1) / 2, y + 23.4, sub, FS["tick"], C["gray"], anchor="middle")
    return s


PREVIEW = Path(os.environ.get("FIG_PREVIEW") or Path(__file__).resolve().parents[2] / "build/figpreview")   # outside paper/


def render(name, w, h, body, outdir, min_font=None, top=0.0, bottom=0.0, fit=False, cards_=None):
    """Print the figure to <outdir>/<name>.pdf at exactly w x h pt; the SVG source and a 300-dpi PNG preview go to PREVIEW
    (build/figpreview by default, which git ignores), so that paper/figures holds only the PDFs the paper includes. Refuses any
    text below min_font (default MIN_FONT) points: the figure is included at the width it is designed at, so this is its
    printed size. top and bottom (points) cut the canvas: the drawing moves up by top and the page is top + bottom shorter
    (negative values add white);
    fit=True sets them from the drawing itself, so that MARGIN points of white stay above its highest mark and below its lowest
    (measured on a first print's 300-dpi raster); cards_ (a dict of cards' arguments) lays the panels out on cards (current version) and
    sizes the canvas to them. With none of them, the default, the SVG is as before."""
    if cards_:                                                              # current version: the panels on cards (see cards)
        body, h = cards(name, w, h, body, **cards_)
        return render(name, w, round(h, 2), body, outdir, min_font)
    if fit:
        import numpy as np
        from PIL import Image
        render(name, w, h, body, outdir, min_font)
        ink = np.flatnonzero((np.asarray(Image.open(PREVIEW / f"{name}.png").convert("RGB")).min(axis=2) < 250).any(axis=1))
        px = 300 / 72                                                       # raster rows per point
        assert ink[0] > 0 and ink[-1] < round(h * px) - 1, f"{name}: a mark at the canvas's edge, so the fit cannot see past it"
        top, bottom = ink[0] / px - MARGIN, h - (ink[-1] + 1) / px - MARGIN   # negative: the canvas grows on that side
        return render(name, w, h, body, outdir, min_font, top=top, bottom=bottom)
    import re
    small = sorted({float(m) for m in re.findall(r'font-size="([0-9.]+)"', body) if float(m) < (min_font or MIN_FONT)})
    if small:
        raise ValueError(f"{name}: text below {min_font or MIN_FONT} pt at print size: {small}")
    off = sorted({float(m) for m in re.findall(r'font-size="([0-9.]+)"', body)} - set(SIZES))
    if off:
        raise ValueError(f"{name}: text sizes off the figures' scale {SIZES}: {off}")
    outdir = Path(outdir).resolve(); outdir.mkdir(parents=True, exist_ok=True); PREVIEW.mkdir(parents=True, exist_ok=True)
    if top or bottom:
        top, bottom = round(top, 2), round(bottom, 2)
        assert top + bottom < h, (name, top, bottom, h)
        body, h = f'<g transform="translate(0,{-top:.2f})">{body}</g>', round(h - top - bottom, 2)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}pt" height="{h}pt" viewBox="0 0 {w} {h}" '
           f'font-family="{SANS}">{body}</svg>')
    (PREVIEW / f"{name}.svg").write_text(svg)
    page = (f'<!doctype html><html><head><meta charset="utf-8"><style>@page{{size:{w}pt {h}pt;margin:0}}'
            f'html,body{{margin:0;padding:0;background:#fff}}svg{{display:block}}</style></head><body>{svg}</body></html>')
    hp = PREVIEW / f"{name}.html"; hp.write_text(page)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--hide-scrollbars",
                    f"--print-to-pdf={outdir / (name + '.pdf')}", f"file://{hp}"], check=True, capture_output=True)
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(outdir / f"{name}.pdf"), str(PREVIEW / name)],
                   check=True)
    # the paper's PDF may hold only Type 1 or embedded TrueType fonts: a glyph that falls back to a Type 3 font stops here
    fonts = subprocess.run(["pdffonts", str(outdir / f"{name}.pdf")], check=True, capture_output=True, text=True).stdout
    if "Type 3" in fonts:
        raise ValueError(f"{name}: a Type 3 font in the PDF:\n{fonts}")
    return outdir / f"{name}.pdf"
