"""The visual guide's geometry figure (fig:guidec): why a part of the state can move the answer more than the whole state.

Nine steps, one drawing each, in the plane of two arrows at the movie review's readout in Qwen2.5-0.5B (step 1: Figure 2's
scale of the answer, stood upright): the change a copy makes
(the base run's last state to the source run's) and the direction the answer reads, drawn upward, so that how far a change
moves the answer, to first order, is its height. The angle is the task's measured one (the map's readout cell: cos 0.19, 79
degrees, asserted to lie within the paper's middle half over two-label cases). Copying along a direction d brings across the
change's part along d, the foot of the perpendicular from the source onto d; the right angle puts every such part on the
circle with diameter base-source (Thales). Its top lies (1 + 1/cos theta)/2 T high and its bottom (1 - 1/cos theta)/2 T low
(Proposition 3, with one readout direction); the whole change, the readout direction and the mean difference
all land at height T. Step 3's direction is DAS's own (cross-entropy, the same point step 8 marks), so that its part and
the rest are Figure 2's 2.98 T and -1.98 T. Step 8 marks where the two losses trained from the same three starts land, measured (exact effects on
the test pairs), at their heights on the circle; at the readout G = T on every pair, so the squared error aimed at G is aimed
at T. Step 9 draws the circles of the paper's median angle and quartiles (paper/sections/numbers_main.tex), at a smaller
scale.
Usage: python -I paper/scripts/fig_guide_c.py [--out=<dir>] [--current]
--current: the current version's figure, in svgfig's one system for all figures (no titles; bold lowercase panel letters; short
labels in the paper's vocabulary; panels on cards), into paper/figures unless --out says otherwise (without --current, the arXiv v1 figure, into build/figures-v1): eight panels in two
rows of four, (a) folding step 1's scale into step 2's drawing (its readout axis carries the ticks and the key), (b)-(h)
steps 3-9, all eight at one scale (step 9's circles included) and on one grid (the base at the same place in every card);
without it, arXiv v1's figure, unchanged.
"""
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata  # noqa: E402
from svgfig import BG, CURRENT, C, FS, L, TEXTW, P, R, T, arrows, circ, pend, pstart, render, tw  # noqa: E402

OUT = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--out=")), str(figdata.ROOT / ("paper/figures" if CURRENT else "build/figures-v1")))
MODEL, TASK = "Qwen2.5-0.5B", "sentiment_movie"
MAP = json.load(open(figdata.ROOT / f"experiments/results/inside/inside_{MODEL}_{TASK}.json"))
RO = max(c["layer"] for c in MAP["cells"])
cell = next(c for c in MAP["cells"] if c["layer"] == RO)
COS = cell["cos_u_b"]; TH = math.acos(COS)
top_of = lambda c: 0.5 * (1 + 1 / c)  # noqa: E731
TOP, BOT = top_of(COS), 0.5 * (1 - 1 / COS)                                  # the circle's highest and lowest heights, in T
mt = cell["mean_T"]
CE = sum(mt[f"das_ce_s{s}_normal"] for s in range(3)) / 3
SQ = sum(mt[f"das_sq_G_s{s}_normal"] for s in range(3)) / 3
B_HAT, U_HAT, TOP_M = mt["b_hat_normal"], mt["u_hat_normal"], mt["v1_mid_normal"]
WIDTH = json.load(open(figdata.ROOT / "paper/scripts/model_configs.json"))[f"Qwen/{MODEL}"]["width"]
NUM = {m.group(1): float(m.group(2)) for m in re.finditer(r"\\newcommand\{\\(roTheta\w+)\}\{([0-9.]+)\}",
                                                          (figdata.ROOT / "paper/sections/numbers_main.tex").read_text())}
ANG = [NUM["roThetaQone"], NUM["roThetaMed"], NUM["roThetaQthree"]]
assert abs(TOP - cell["one_angle"]) < 1e-6 and NUM["roThetaQone"] <= math.degrees(TH) <= NUM["roThetaQthree"]   # a typical angle
assert abs(B_HAT - 1) < 0.01 and abs(U_HAT - 1) < 0.05

W = TEXTW
FN = FS["axis"]                                                             # the guides' running text
b = arrows(("an", C["net"]), ("ad", C["das"]), ("au", C["unt"]), ("ag", C["gray"]), ("at", C["nat"]), ("ap", C["muted"]), size=4.2)
PART = C["muted"]   # a part patched along any direction d is grey; orange is kept for a direction DAS trained (steps 3 and 8)
if not CURRENT:                                                                # the current version: the caption states it
    b += T(0, 10, "Why a part of the state can move the answer more than the whole state", FS["letter"], weight=600)
    b += T(0, 19.6, f"{MODEL}, the movie review's last state, drawn in the plane of the change a patch makes and the direction "
                    f"the answer reads", FS["sub"], C["muted"])

HT = 14.0                                                                    # points per T of height
Ld = HT / COS
dvec = (Ld * math.sin(TH), Ld * COS)
PW = W / 3
ROWS = [(30.0, 1.0), (30.0 + 113.0, 2.0), (30.0 + 113.0 + 136.0, 2.0)]      # top of each row; rows 2 and 3 hold the circle
if CURRENT:                                                                     # no captions under the panels: each row 9 pt under the last
    ROWS = [(30.0, 1.0), (30.0 + 84.0, 2.0), (30.0 + 84.0 + 114.0, 2.0)]
def frame(n):
    row = n // 3
    x0, y0 = (n % 3) * PW, ROWS[row][0]
    above = (TOP + 0.45) if row else 3.0
    return x0, y0, (x0 + 30, y0 + 15 + above * HT)
at = lambda Bp, v: (Bp[0] + v[0], Bp[1] - v[1])  # noqa: E731
def part(phi):
    u = (math.sin(phi), math.cos(phi)); k = dvec[0] * u[0] + dvec[1] * u[1]
    return (k * u[0], k * u[1]), u
def wrap(text, width, size):
    out, cur = [], ""
    text = re.sub(r"(\d) T\b", "\\1\u00a0T", text)               # a number keeps its unit
    for wd in text.split(" "):
        t = (cur + " " + wd).strip()
        if tw(t, size) > width and cur:
            out.append(cur); cur = wd
        else:
            cur = t
    return out + [cur]
def circle(Bp, stroke, sw=0.8, scale=1.0, dv=None, op=None):
    dv = dv or dvec
    cx, cy, r = Bp[0] + dv[0] / 2, Bp[1] - dv[1] / 2, math.hypot(*dv) / 2
    o = f' opacity="{op}"' if op else ""
    return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="none" stroke="{stroke}" stroke-width="{sw}"{o}/>'
def arc_above(Bp, h, col, sw=2.6):
    cx, cy, r = Bp[0] + dvec[0] / 2, Bp[1] - dvec[1] / 2, Ld / 2
    y = Bp[1] - h * HT; dx = math.sqrt(max(r * r - (y - cy) ** 2, 0))
    return (f'<path d="M{cx - dx:.2f},{y:.2f} A{r:.2f},{r:.2f} 0 0 1 {cx + dx:.2f},{y:.2f}" fill="none" stroke="{col}" '
            f'stroke-width="{sw}" stroke-linecap="round" opacity="0.9"/>')
def on_circle(Bp, h, side):
    """The point of the circle at height h (in T), on the right (side=1) or left (side=-1) of its top."""
    cx, cy, r = Bp[0] + dvec[0] / 2, Bp[1] - dvec[1] / 2, Ld / 2
    y = Bp[1] - h * HT
    return (cx + side * math.sqrt(max(r * r - (y - cy) ** 2, 0)), y)
def level(x0, Bp, h, lab, col):
    y = Bp[1] - h * HT
    return L(x0 + 10, y, x0 + PW - 8, y, C["line"], 0.5, dash="1.5 1.8") + T(x0 + PW - 8, y - 2.2, lab, FS["tick"], col, anchor="end", weight=600)
def right_angle(Pp, u, toS, s=3.0):
    a = (u[0] * s, -u[1] * s); n_ = math.hypot(*toS); bb = (toS[0] / n_ * s, toS[1] / n_ * s)
    return P(f"M{Pp[0] - a[0]:.2f},{Pp[1] - a[1]:.2f} L{Pp[0] - a[0] + bb[0]:.2f},{Pp[1] - a[1] + bb[1]:.2f} "
             f"L{Pp[0] + bb[0]:.2f},{Pp[1] + bb[1]:.2f}", C["muted"], 0.5)
up = lambda Bp, h=None: L(Bp[0], Bp[1] + 2, Bp[0], Bp[1] - (h or TOP + 0.4) * HT, C["unt"], 0.9, marker="au")  # noqa: E731
base = lambda Bp, lab=True: circ(*Bp, 2.3, C["gray"]) + (T(Bp[0] - 4, Bp[1] + 2.2, "base", FN, C["muted"], anchor="end") if lab else "")  # noqa: E731
def source(S, lab=True, dy=9.5):
    return circ(*S, 2.4, C["net"]) + (T(S[0], S[1] + dy, "source", FN, C["net"], anchor="middle") if lab else "")
def change(Bp, S, col=None, w=1.2):
    return L(*Bp, S[0] - 3, S[1] + 0.6, col or C["net"], w, marker="an")
def part_arrow(Bp, Pp, w=1.4, col=None, gap=3.2):
    """An arrow from the base to a part's point, ending gap short of it along its own direction, and the point."""
    n_ = math.hypot(Pp[0] - Bp[0], Pp[1] - Bp[1]); ux_, uy_ = (Pp[0] - Bp[0]) / n_, (Pp[1] - Bp[1]) / n_
    return L(*Bp, Pp[0] - gap * ux_, Pp[1] - gap * uy_, col or PART, w, marker="ap") + circ(*Pp, 2.3, col or PART)

def phi_at(h, side):
    """The direction whose part lands on the circle at height h (in T), right (side=1) or left of the top: its angle from
    the direction the answer reads, as part() takes it."""
    px, py = on_circle((0.0, 0.0), h, side)
    return math.atan2(px, -py)
PHI3 = phi_at(CE, 1)                                                         # step 3: DAS's own direction, step 8's point
P3 = part(PHI3)[0][1] / HT                                                   # its part, in T
assert abs(P3 - CE) < 1e-9, (P3, CE)
STEPS = [
    ("The answer reads a direction", "The answer's scale, upright: how high a change goes is how far it moves the answer, to first "
                                     "order."),                          # the caption names Figure 2: no number in the artwork
    ("Patch the whole state", f"The change runs almost sideways, at {math.degrees(TH):.1f}\u00b0 to the direction the answer "
                             f"reads: the answer sees only T."),
    ("Patch one direction d", f"Only DAS's part along d comes across, {P3:.2f} T. The rest, at a right angle, lowers the "
                             f"effect: {1 - P3:.2f} T. Together, T.".replace("-", "\u2212")),
    ("Turn d", "Each direction brings its own part, and moves the answer by that part's height."),
    ("Every part ends on one circle", "The right angle at each foot puts every part on the circle whose diameter joins base "
                                       "and source: Thales' theorem."),
    (f"The maximum: {TOP:.1f} T", f"The highest part moves the answer {TOP / 1:.1f} times as far as the whole state; the lowest, "
                              f"{BOT:.1f} T, the wrong way.".replace("-", "\u2212")),
    ("Two directions give T", f"The direction the answer reads and the change itself, the mean difference, both give "
                                 f"T (measured {B_HAT:.2f} and {U_HAT:.2f})."),
    ("The point depends on the loss", f"Measured: cross-entropy DAS near the maximum ({CE:.2f} T); the squared "
                                 f"error, aimed at T, near the whole state ({SQ:.2f} T)."),
    ("The angle sets the circle", f"The paper's angles, interquartile range {ANG[0]:.1f} to {ANG[2]:.1f}\u00b0 (median "
                                  f"{ANG[1]:.1f}\u00b0): maxima of {top_of(math.cos(math.radians(ANG[0]))):.1f} to "
                                  f"{top_of(math.cos(math.radians(ANG[2]))):.1f} T, predicted before training."),
]
if not CURRENT:                                                                 # arXiv v1: nine steps, three rows of three
    for n, (title, cap) in enumerate(STEPS):
        x0, y0, Bp = frame(n)
        S = at(Bp, dvec)
        b += circ(x0 + 6, y0 + 3.2, 5.0, C["ink"]) + T(x0 + 6, y0 + 5.6, str(n + 1), FN, C["paper"], anchor="middle", weight=700)
        b += T(x0 + 14.5, y0 + 5.6, title, FS["title"], weight=600)
        assert 14.5 + tw(title, FS["title"], 600) <= PW - 6, f"step {n + 1}'s title runs into the next panel"
        bottom = Bp[1] + (1.3 if n < 3 else -BOT + 0.65) * HT
        lines = wrap(cap, PW - 14, FN)
        assert len(lines) <= 3, (title, lines)
        for q, ln in enumerate(lines):
            b += T(x0 + 2, bottom + 9 + 7.4 * q, ln, FN, C["muted"])
        if n == 0:
            b += up(Bp, 3.4)
            for h in (-1, 0, 1, 2, 3):
                y = Bp[1] - h * HT
                b += L(Bp[0] - 2.5, y, Bp[0] + 2.5, y, C["unt"], 0.6)
                b += T(Bp[0] - 5, y + 2, {0: "0", 1: "T", -1: "\u2212T"}.get(h, f"{h}T"), FS["tick"], C["unt"], anchor="end")
            b += T(Bp[0] + 6, Bp[1] - 3.15 * HT, "the direction the", FN, C["unt"]) + T(Bp[0] + 6, Bp[1] - 3.15 * HT + 7.4, "answer reads", FN, C["unt"])
            b += T(Bp[0] + 14, Bp[1] - HT + 2.2, "toward \u201cterrible\u201d", FN, C["muted"])
            b += T(Bp[0] + 14, Bp[1] + HT * 0.75 + 2.2, "toward \u201cgreat\u201d", FN, C["muted"])
            b += L(Bp[0] + 9, Bp[1] - 0.3 * HT, Bp[0] + 9, Bp[1] - 0.95 * HT, C["muted"], 0.5, marker="ag")
            b += L(Bp[0] + 9, Bp[1] + 0.2 * HT, Bp[0] + 9, Bp[1] + 0.6 * HT, C["muted"], 0.5, marker="ag")
            b += base(Bp, False) + T(Bp[0] + 14, Bp[1] + 2.2, "the base run's state", FN, C["muted"])
        elif n == 1:
            b += up(Bp, 3.4) + level(x0, Bp, 1, "T", C["net"])
            a1, r_ = -math.pi / 2 + TH, 13.0
            b += P(f"M{Bp[0]:.2f},{Bp[1] - r_:.2f} A{r_},{r_} 0 0 1 {Bp[0] + r_ * math.cos(a1):.2f},{Bp[1] + r_ * math.sin(a1):.2f}", C["muted"], 0.6)
            b += T(Bp[0] + 6, Bp[1] - HT - 3.2, f"{math.degrees(TH):.1f}\u00b0", FN, C["muted"])   # over the T level
            b += change(Bp, S) + base(Bp) + source(S)
        elif n == 2:
            pv, u = part(PHI3); Pp = at(Bp, pv)
            k_ = pv[0] * u[0] + pv[1] * u[1]
            dmx, dmy = (Bp[0] + Pp[0]) / 2, (Bp[1] + Pp[1]) / 2                  # "d" beside the arrow's middle, on its upper left
            # step 3's d is DAS's own direction (step 8's point, Figure 2's step 3): orange, as every direction DAS trained
            b += level(x0, Bp, pv[1] / HT, f"{pv[1] / HT:.2f} T", C["das"])                                       # under the points
            b += level(x0, Bp, 1, "T", C["net"])
            b += up(Bp, 3.4) + T(dmx - 6.5 * u[1] - 3, dmy - 6.5 * u[0] + 1, "d", FN, C["das"], anchor="end", weight=600, italic=True)
            n_ = math.hypot(S[0] - Bp[0], S[1] - Bp[1])
            b += L(*Bp, S[0] - 2.8 * (S[0] - Bp[0]) / n_, S[1] - 2.8 * (S[1] - Bp[1]) / n_, C["netl"], 1.0)   # the whole change, faint
            tS = (S[0] - Pp[0], S[1] - Pp[1]); nS = math.hypot(*tS); tS = (tS[0] / nS, tS[1] / nS)
            b += right_angle(Pp, u, (S[0] - Pp[0], S[1] - Pp[1]), s=3.4)
            b += L(Pp[0] + 3.0 * tS[0], Pp[1] + 3.0 * tS[1], S[0] - 3.4 * tS[0], S[1] - 3.4 * tS[1], C["gray"], 1.0, marker="ag")   # the rest
            # the rest's words in two lines right of its line, between the two levels' labels and inside the panel
            lab3 = ("the rest,", f"{1 - pv[1] / HT:.2f} T".replace("-", "\u2212"))
            mx, my = (Pp[0] + S[0]) / 2, (Pp[1] + S[1]) / 2
            lx3 = max(Pp[0] + (q_ - Pp[1]) / (S[1] - Pp[1]) * (S[0] - Pp[0]) for q_ in (my - 9, my + 2)) + 4   # right of the line
            for q, t3 in enumerate(lab3):
                b += T(lx3, my - 4 + 7.4 * q, t3, FN, C["gray"], weight=600)
            assert lx3 + max(tw(t3, FN, 600) for t3 in lab3) < x0 + PW - 2, "the rest's words leave the panel"
            assert Pp[1] + 3 < my - 4 - 4.6 and my - 4 + 7.4 < S[1] - 4.6, "the rest's words meet a level's label"
            ue = (pv[0] / k_, -pv[1] / k_)                                       # u in page coordinates
            b += L(*Bp, Pp[0] - 4.6 * ue[0], Pp[1] - 4.6 * ue[1], C["das"], 1.4, marker="ad") + circ(*Pp, 2.3, C["das"])
            b += base(Bp) + source(S)
        elif n == 3:
            b += up(Bp) + change(Bp, S, C["netl"], 1.0)
            for deg, op in ((-20, 0.55), (22, 0.8), (55, 1.0)):
                pv, u = part(math.radians(deg)); Pp = at(Bp, pv)
                b += L(*S, *Pp, C["grayl"], 0.5, dash="1.2 1.2")
                b += f'<g opacity="{op}">' + part_arrow(Bp, Pp, 1.2) + "</g>"
                yl_ = Pp[1] - 2.5 if pv[1] >= 0 else Pp[1] + 8.5                   # under a part that goes the wrong way
                b += T(Pp[0] + 4, yl_, f"{pv[1] / HT:.1f} T".replace("-", "\u2212"), FS["tick"], PART, weight=600)
            b += base(Bp) + source(S)
        elif n == 4:
            b += up(Bp) + circle(Bp, C["grayl"], 2.0)
            for deg in range(-70, 171, 16):
                pv, u = part(math.radians(deg)); Pp = at(Bp, pv)
                b += L(*Bp, *Pp, PART, 0.45, op=0.45) + circ(*Pp, 1.6, PART)
            pv, u = part(math.radians(22)); Pp = at(Bp, pv)
            b += L(*S, *Pp, C["gray"], 0.5, dash="1.2 1.2") + right_angle(Pp, u, (S[0] - Pp[0], S[1] - Pp[1]))
            b += base(Bp) + source(S, False) + T(S[0] + 5, S[1] + 2.2, "source", FN, C["net"])
            assert S[0] + 5 + tw("source", FN) < x0 + PW - 2, "step 5's source label runs into the next panel"
        elif n == 5:
            b += up(Bp) + circle(Bp, C["grayl"], 0.9) + arc_above(Bp, 1.0, C["dasl"], 2.0)   # where a part beats the whole: DAS's tint
            cx = Bp[0] + dvec[0] / 2
            for h, col in ((TOP, C["das"]), (1, C["net"])):
                b += L(x0 + 10, Bp[1] - h * HT, x0 + PW - 8, Bp[1] - h * HT, C["line"], 0.5, dash="1.5 1.8")
            b += T(cx, Bp[1] - TOP * HT - 5, f"+{TOP:.1f} T, the maximum", FS["tick"], C["tgray"], anchor="middle", weight=600)   # the maximum: geometry, not DAS
            b += T(S[0] + 5, S[1] - 2.6, "T", FS["tick"], C["net"], weight=600)
            b += T(cx + 6, Bp[1] - BOT * HT + 7.4, f"\u2212{-BOT:.1f} T, the least", FS["tick"], C["gray"], weight=600)
            b += circ(cx, Bp[1] - TOP * HT, 3.0, C["tgray"]) + circ(cx, Bp[1] - BOT * HT, 2.6, C["gray"]) + base(Bp, False) + source(S, False)
            b += T(cx, Bp[1] - 1.9 * HT, "exceeds the whole", FN, C["muted"], anchor="middle", italic=True)
        elif n == 6:
            b += up(Bp) + circle(Bp, C["grayl"], 0.9)
            Rw = (Bp[0], Bp[1] - HT)
            b += L(Bp[0], Bp[1] - HT, S[0], S[1], C["line"], 0.5, dash="1.5 1.8")
            b += circ(*Rw, 2.6, C["unt"]) + T(Rw[0] + 5, Rw[1] - 4, "the direction it reads", FN, C["unt"])
            b += circ(*S, 3.3, "none", C["nat"], 1.0) + source(S, False)
            b += T(S[0] - 2, S[1] + 10, "the change itself", FN, C["nat"], anchor="end")
            b += base(Bp)
        elif n == 7:
            b += up(Bp) + circle(Bp, C["grayl"], 0.9) + arc_above(Bp, 1.0, C["dasl"], 2.0)
            pc = on_circle(Bp, CE, 1); ps = on_circle(Bp, SQ, -1)
            # cross-entropy's words close to its point: its name centred over it, between the circle's top and the title; its
            # value just right of it, from the first place where the circle (and its tinted arc) has dropped clear of the words
            cx8, cy8, r8 = Bp[0] + dvec[0] / 2, Bp[1] - dvec[1] / 2, Ld / 2
            l1, l2 = pc[1] - 6.5, pc[1] + 2.2
            box_bot = l2 + 0.18 * FN
            x2 = cx8 + math.sqrt(max(r8 ** 2 - (box_bot - cy8 + 2.5) ** 2, 0)) + 0.5   # the circle is 2.5 below the words from here
            x2 = max(x2, pc[0] + 5.5)
            CEL = "cross-entropy"
            b += circ(*pc, 3.0, C["das"]) + T(pc[0], l1, CEL, FN, C["das"], anchor="middle", weight=600)
            b += T(x2, l2, f"{CE:.2f} T", FN, C["das"])
            for t8, (bx0, by0, bx1, by1) in ((CEL, (pc[0] - tw(CEL, FN, 600) / 2, l1 - 0.70 * FN,
                                                    pc[0] + tw(CEL, FN, 600) / 2, l1 + 0.18 * FN)),
                                             (f"{CE:.2f} T", (x2, l2 - 0.70 * FN, x2 + tw(f"{CE:.2f} T", FN), box_bot))):
                nx8 = min(max(cx8, bx0), bx1); ny8 = min(max(cy8, by0), by1)
                assert math.hypot(nx8 - cx8, ny8 - cy8) > r8 + 2.0, ("step 8's words meet the circle", t8)
                assert bx1 < x0 + PW - 1.5 and by0 > y0 + 5.6 + 2.5 and bx0 > Bp[0] + 2.0, ("step 8's words leave their room", t8)
            assert x2 - pc[0] < 12, "step 8's value strays from its point"
            b += R(ps[0] - 2.4, ps[1] - 2.4, 4.8, 4.8, BG, r=0.5, stroke=C["das"], sw=0.9)
            b += T(ps[0] + 5, ps[1] - 3, "squared error", FN, C["das"]) + T(ps[0] + 5, ps[1] + 4.8, f"{SQ:.2f} T", FN, C["das"])
            b += base(Bp, False) + source(S, False)
        else:
            h9 = 7.2                                                             # a smaller scale, so that the widest circle fits
            B9 = (Bp[0] - 6, Bp[1] - 0.75 * HT)
            lx = B9[0] + h9 / math.cos(math.radians(ANG[2])) * 1.0 + 6           # labels to the right of the widest circle
            b += L(B9[0], B9[1] - h9, lx - 4, B9[1] - h9, C["line"], 0.5, dash="1.5 1.8") + T(lx, B9[1] - h9 + 2.2, "T", FS["tick"], C["net"], weight=600)
            for a, col in zip(ANG, (C["gray"], C["tgray"], C["gray"])):           # the median's circle and top in the top's colour
                c_ = math.cos(math.radians(a)); l_ = h9 / c_
                dv = (l_ * math.sin(math.radians(a)), l_ * c_)
                b += circle(B9, col, 1.5 if col == C["tgray"] else 0.7, dv=dv)
                tx, ty = B9[0] + dv[0] / 2, B9[1] - top_of(c_) * h9
                b += circ(tx, ty, 1.9, col) + L(tx + 2.5, ty, lx - 3, ty, col, 0.4, dash="1 1.2")
                b += T(lx, ty + 2.2, f"{a:.1f}\u00b0: {top_of(c_):.1f} T", FS["tick"], col, weight=600)
                b += circ(B9[0] + dv[0], B9[1] - dv[1], 1.5, C["net"])
            b += L(B9[0], B9[1] + 2, B9[0], B9[1] - 5.2 * h9, C["unt"], 0.9, marker="au") + circ(*B9, 2.3, C["gray"])
    LAM1, LAMD = cell["lambda1_mid"] / cell["T_test"], cell["lambdaD_mid"] / cell["T_test"]
    foot = (f"For one pair the circle is exact (in all {WIDTH} numbers, a sphere with the same highest and lowest points); heights "
            f"are first order. The drawing uses the task's mean change and readout direction, so its top, {TOP:.2f} T, is the maximum "
            f"the angle predicts. One direction serves all 100 pairs, each with its own circle, so its mean effect lies between "
            f"\u2212{-LAMD:.2f} and {LAM1:.2f} T (M's eigenvalues); measured, the top eigenvector gives {TOP_M:.2f} T.")
    assert len(wrap(foot, W, FS["note"])) <= 3, wrap(foot, W, FS["note"])
    fy = ROWS[2][0] + 142
    for q, ln in enumerate(wrap(foot, W, FS["note"])):
        b += T(0, fy + 7.6 * q, ln, FS["note"], C["muted"])
    H = fy + 7.6 * len(wrap(foot, W, FS["note"])) - 2

    render("fig_guide_c", W, H, b, OUT)
else:
    # ---- the current version: the nine steps' drawings on eight cards, two rows of four. (a) folds the answer's scale into the
    # whole-state patch: its readout axis carries the ticks and the key (what up and down mean, the base run's state), and the
    # change runs from its base. One coordinate system, repeated: every panel, (h) included, draws at one scale, HJ points per
    # T in height and in width, around one base point BJ on its measuring page, and every card puts the base at the same place
    # (BX from its left edge, BY from its top), so that the base line and T's line run at the same heights in both rows and the
    # readout axis at the same x in every card; (h)'s widest circle is the one exception it allows, its base moving left in
    # its card only if the circle would otherwise leave the figure. One rule per kind of label: a value sits over its point
    # (under it for a point below the base), centred, moved sideways only to clear the axis or a circle; the base is named
    # under it to the left, the source under it, T left of the axis where (a) prints its tick, the readout direction beside
    # the axis's tip. Where a long label has no room, its words run on to a second line, unchanged.
    import numpy as np
    from svgfig import CARD, LETTER_AT, letter, _ink
    HJ, BJ = 11.0, (70.0, 120.0)
    FT = FS["tick"]
    def setscale(ht):
        """Draw at ht points per T: the helpers above read HT, Ld and dvec."""
        global HT, Ld, dvec
        HT, Ld = ht, ht / COS
        dvec = (Ld * math.sin(TH), Ld * COS)
    def box_(x, y, s, size=FN, weight=400, anchor="start"):
        """The box overlaps.py gives a label: 0.70 em up from its baseline, 0.18 em down."""
        w_ = tw(s, size, weight); x0_ = x - (w_ if anchor == "end" else w_ / 2 if anchor == "middle" else 0)
        return x0_, y - 0.70 * size, x0_ + w_, y + 0.18 * size
    def clear_of(cen, r_, bx, inside, gap=1.6):
        """A label's box lies inside (or outside) the circle of centre cen and radius r_ (its stroke's middle), gap from it."""
        far = max(math.hypot(px - cen[0], py - cen[1]) for px in (bx[0], bx[2]) for py in (bx[1], bx[3]))
        nx_, ny_ = min(max(cen[0], bx[0]), bx[2]), min(max(cen[1], bx[1]), bx[3])
        return far < r_ - gap if inside else math.hypot(nx_ - cen[0], ny_ - cen[1]) > r_ + gap
    def clear_of_circle(Bp, bx, inside, gap=1.6):
        return clear_of((Bp[0] + dvec[0] / 2, Bp[1] - dvec[1] / 2), Ld / 2, bx, inside, gap)
    setscale(HJ)
    Bp = BJ
    S = at(Bp, dvec)
    cx = Bp[0] + dvec[0] / 2
    YT = Bp[1] - HT                                                          # T's height on the page
    YRD = Bp[1] - TOP * HT - 0.45 - 1.6 - 0.18 * FN                          # the readout direction's name: beside the axis's tip,
    #                                                                          clear over a circle's top
    def tname(Bp):
        """T's name, left of the axis at T's height, where (a) prints its tick."""
        return T(Bp[0] - 5, Bp[1] - HT + 2, "T", FT, C["net"], anchor="end", weight=600)
    def level(Bp, h, x1=None):
        """A level, light and dashed, from just right of T's name to the source's x (or x1)."""
        y = Bp[1] - h * HT
        return L(Bp[0] - 3, y, Bp[0] + dvec[0] if x1 is None else x1, y, C["line"], 0.5, dash="1.5 1.8")
    def base_n(Bp):
        """The base, named under it to the left (clear of the parts and circles that leave it to the right)."""
        return circ(*Bp, 2.3, C["gray"]) + T(Bp[0] - 0.5, Bp[1] + 9.5, "base", FN, C["muted"], anchor="end")
    def over(P, r, text, size, col, weight=600, xmin=None, xmax=None, below=False):
        """A value over its point (under it, below=True): centred on it, its box r + 1.2 from the point, moved right to
        start at xmin or left to end at xmax."""
        w_ = tw(text, size, weight); x = P[0] - w_ / 2
        x = max(x, xmin) if xmin is not None else x
        x = min(x, xmax - w_) if xmax is not None else x
        y = P[1] + r + 1.2 + 0.70 * size if below else P[1] - r - 1.2 - 0.18 * size
        return T(x, y, text, size, col, weight=weight), (x, y)
    P_ = {}                                                                  # each panel's drawing, around BJ

    # (a) the answer's scale on the readout axis, and the whole-state patch from its base
    o = up(Bp)
    for h in (-1, 0, 1, 2, 3):
        y = Bp[1] - h * HT
        o += L(Bp[0] - 2.5, y, Bp[0] + 2.5, y, C["unt"], 0.6)
        o += T(Bp[0] - 5, y + 2, {0: "0", 1: "T", -1: "−T"}.get(h, f"{h}T"), FT, C["unt"], anchor="end")
    o += T(Bp[0] + 4.5, YRD, "readout direction", FN, C["unt"])
    a1, r_ = -math.pi / 2 + TH, HT - 1.5                                     # the angle, under T's level
    o += P(f"M{Bp[0]:.2f},{Bp[1] - r_:.2f} A{r_},{r_} 0 0 1 {Bp[0] + r_ * math.cos(a1):.2f},{Bp[1] + r_ * math.sin(a1):.2f}", C["muted"], 0.6)
    yth = Bp[1] - HT - 3.2
    o += T(Bp[0] + 6, yth, f"θ = {math.degrees(TH):.1f}°", FN, C["muted"])   # over T's level
    ym = (YRD + 0.18 * FN + yth - 0.70 * FN) / 2                             # the room between the two labels: what up means
    o += L(Bp[0] + 9, ym + 3.0, Bp[0] + 9, ym - 2.4, C["muted"], 0.5, marker="ag")
    o += T(Bp[0] + 14, ym + 0.26 * FN, "toward “terrible”", FN, C["muted"])
    assert ym + 3.0 < yth - 0.70 * FN - 1.0 and ym - 3.0 > YRD + 0.18 * FN + 1.0, "(a): the key's arrow meets a label"
    o += change(Bp, S) + base(Bp, False) + source(S)
    yb = Bp[1] + 8.4                                                         # the base, named and keyed, under the change: the
    o += T(Bp[0] + 4.5, yb, "base", FN, C["muted"]) + T(Bp[0] + 4.5, yb + 7.4, "the base run's state", FN, C["muted"])
    yg = yb + 2 * 7.4                                                        # other panels' place for its name holds the 0 tick
    o += L(Bp[0] + 9, yg - 4.2, Bp[0] + 9, yg + 0.6, C["muted"], 0.5, marker="ag")
    o += T(Bp[0] + 14, yg, "toward “great”", FN, C["muted"])
    P_["a"] = o

    # (b) one direction d, DAS's own: its part, 2.98 T, and the rest, -1.98 T
    pv, u = part(PHI3); Pp = at(Bp, pv)
    k_ = pv[0] * u[0] + pv[1] * u[1]
    dmx, dmy = (Bp[0] + Pp[0]) / 2, (Bp[1] + Pp[1]) / 2
    lab3 = ("the rest,", f"{1 - pv[1] / HT:.2f} T".replace("-", "−"))
    y31 = Pp[1] + 2.0 + 0.70 * FN                                            # the rest's words: the first line 2 pt under the upper level
    y32 = y31 + 7.4
    xat = lambda yy: Pp[0] + (yy - Pp[1]) / (S[1] - Pp[1]) * (S[0] - Pp[0])  # noqa: E731   the rest's line, at height yy
    lx3 = [xat(y3 + 0.18 * FN) + 3.5 for y3 in (y31, y32)]                  # right of the line, each at its own foot
    o = level(Bp, pv[1] / HT) + level(Bp, 1) + tname(Bp)
    o += up(Bp) + T(dmx - 6.5 * u[1] - 3, dmy - 6.5 * u[0] + 1, "d", FN, C["das"], anchor="end", weight=600, italic=True)
    n_ = math.hypot(S[0] - Bp[0], S[1] - Bp[1])
    o += L(*Bp, S[0] - 2.8 * (S[0] - Bp[0]) / n_, S[1] - 2.8 * (S[1] - Bp[1]) / n_, C["netl"], 1.0)   # the whole change, faint
    tS = (S[0] - Pp[0], S[1] - Pp[1]); nS = math.hypot(*tS); tS = (tS[0] / nS, tS[1] / nS)
    o += right_angle(Pp, u, (S[0] - Pp[0], S[1] - Pp[1]), s=3.4)
    o += L(Pp[0] + 3.0 * tS[0], Pp[1] + 3.0 * tS[1], S[0] - 3.4 * tS[0], S[1] - 3.4 * tS[1], C["gray"], 1.0, marker="ag")   # the rest
    for t3, x3, y3 in zip(lab3, lx3, (y31, y32)):
        o += T(x3, y3, t3, FN, C["gray"], weight=600)
    assert y32 + 0.18 * FN < S[1] - 2.0, "the rest's words reach T's level"
    ue = (pv[0] / k_, -pv[1] / k_)
    o += L(*Bp, Pp[0] - 4.6 * ue[0], Pp[1] - 4.6 * ue[1], C["das"], 1.4, marker="ad") + circ(*Pp, 2.3, C["das"])
    o += over(Pp, 2.3, f"{pv[1] / HT:.2f} T", FT, C["das"])[0]
    o += base_n(Bp) + source(S)
    P_["b"] = o

    # (c) turn d: each direction brings its own part
    o = up(Bp) + change(Bp, S, C["netl"], 1.0)
    for deg, op in ((-20, 0.55), (22, 0.8), (55, 1.0)):
        pv, u = part(math.radians(deg)); Pp = at(Bp, pv)
        o += L(*S, *Pp, C["grayl"], 0.5, dash="1.2 1.2")
        o += f'<g opacity="{op}">' + part_arrow(Bp, Pp, 1.2) + "</g>"
        o += over(Pp, 2.3, f"{pv[1] / HT:.1f} T".replace("-", "−"), FT, PART, xmin=Bp[0] + 4.5, below=pv[1] < 0)[0]
    o += base_n(Bp) + source(S)
    P_["c"] = o

    # (d) every part ends on one circle
    o = up(Bp) + circle(Bp, C["grayl"], 2.0)
    for deg in range(-70, 171, 16):
        pv, u = part(math.radians(deg)); Pp = at(Bp, pv)
        o += L(*Bp, *Pp, PART, 0.45, op=0.45) + circ(*Pp, 1.6, PART)
    pv, u = part(math.radians(22)); Pp = at(Bp, pv)
    o += L(*S, *Pp, C["gray"], 0.5, dash="1.2 1.2") + right_angle(Pp, u, (S[0] - Pp[0], S[1] - Pp[1]))
    # the source's name: under the source the circle runs on, so inside the circle, left of it, in the wedge between the
    # parts of the two directions nearest it (90 degrees: along the base's level; 74: just under the source)
    xs_ = S[0] - 4.5; x0s = xs_ - tw("source", FN)
    lo_ = Bp[1]
    p74 = at(Bp, part(math.radians(74))[0])
    hi_ = Bp[1] + (x0s - Bp[0]) / (p74[0] - Bp[0]) * (p74[1] - Bp[1])       # the 74-degree part's line, over the words' start
    ys_ = (lo_ + hi_) / 2 + 0.26 * FN
    assert lo_ - (ys_ + 0.18 * FN) > 1.2 and (ys_ - 0.70 * FN) - hi_ > 1.2, "(d): the source's name meets a part"
    o += base_n(Bp) + source(S, False) + T(xs_, ys_, "source", FN, C["net"], anchor="end")
    P_["d"] = o

    # (e) the circle's top and bottom: the top is the maximum the angle predicts
    o = up(Bp) + circle(Bp, C["grayl"], 0.9) + arc_above(Bp, 1.0, C["dasl"], 2.0)   # where a part beats the whole: DAS's tint
    o += level(Bp, TOP) + level(Bp, 1) + tname(Bp)
    top_e, bot_e = (cx, Bp[1] - TOP * HT), (cx, Bp[1] - BOT * HT)
    MX = (f"+{TOP:.1f} T,", "predicted from θ")                         # over the top, on two lines; the block centred on it,
    wmx = [tw(t_, FT, 600) for t_ in MX]                                      # moved right just enough to clear the axis's tip
    xc = max(cx, Bp[0] + 4.0 + max(wmx) / 2)
    y2 = top_e[1] - 3.0 - 1.2 - 0.18 * FT
    for t_, w_, y_ in zip(MX, wmx, (y2 - 7.0, y2)):
        o += T(xc - w_ / 2, y_, t_, FT, C["tgray"], weight=600)
    o += over(bot_e, 2.6, f"−{-BOT:.1f} T, the least", FT, C["gray"], below=True)[0]
    o += circ(*top_e, 3.0, C["tgray"]) + circ(*bot_e, 2.6, C["gray"]) + base(Bp, False) + source(S, False)
    o += T(cx, Bp[1] - 1.9 * HT, "above T", FN, C["muted"], anchor="middle", italic=True)
    P_["e"] = o

    # (f) two directions give T: the readout direction's part and the change itself (the difference of means)
    o = up(Bp) + circle(Bp, C["grayl"], 0.9) + level(Bp, 1)
    Rw = (Bp[0], Bp[1] - HT)
    # each point's value over it, inside the circle: moved right off the axis, left off the circle; the difference of means'
    # name under its ring, on two lines (on one, it would cross the circle)
    yv = Rw[1] - 1.8 - 0.18 * FN
    o += circ(*Rw, 2.6, C["unt"]) + T(Rw[0] + 4.5, yv, f"{B_HAT:.2f} T", FN, C["unt"])
    o += T(Rw[0] + 4.5, YRD, "readout direction", FN, C["unt"])
    o += circ(*S, 3.3, "none", C["nat"], 1.0) + source(S, False)
    xf = S[0] - 5.5
    yf2 = S[1] + 3.3 + 1.6 + 0.70 * FN                                       # the difference's name: under the ring
    o += T(xf, yv, f"{U_HAT:.2f} T", FN, C["nat"], anchor="end")
    for q, t_ in enumerate(("difference", "of means")):
        o += T(xf, yf2 + 7.4 * q, t_, FN, C["nat"], anchor="end")
    for x_, y_, t_, an in ((Rw[0] + 4.5, yv, f"{B_HAT:.2f} T", "start"), (xf, yv, f"{U_HAT:.2f} T", "end"),
                           (xf, yf2, "difference", "end"), (xf, yf2 + 7.4, "of means", "end")):
        assert clear_of_circle(Bp, box_(x_, y_, t_, anchor=an), True), ("(f): a label meets the circle", t_)
    assert clear_of_circle(Bp, box_(Rw[0] + 4.5, YRD, "readout direction"), False), "(f): the readout direction's name meets the circle"
    o += base_n(Bp)
    P_["f"] = o

    # (g) where the two losses land
    pc = on_circle(Bp, CE, 1); ps = on_circle(Bp, SQ, -1)
    o = level(Bp, 1) + tname(Bp)                                             # T's level, where the squared error lands
    o += up(Bp) + circle(Bp, C["grayl"], 0.9) + arc_above(Bp, 1.0, C["dasl"], 2.0)
    o += circ(*pc, 3.0, C["das"])
    t_, (xv, yv) = over(pc, 3.0, f"{CE:.2f} T", FN, C["das"], weight=400)    # cross-entropy's value over its point, its name over
    o += t_                                                                  # that, ending no further right than the source
    CEL = "DAS, cross-entropy"
    xce = min(pc[0] - tw(CEL, FN, 600) / 2, S[0] + 2.4 - tw(CEL, FN, 600))
    o += T(xce, yv - 7.4, CEL, FN, C["das"], weight=600)
    o += R(ps[0] - 2.4, ps[1] - 2.4, 4.8, 4.8, BG, r=0.5, stroke=C["das"], sw=0.9)
    # the squared error's words, right of its square: the first over T's level, the rest under it, its value last; the two
    # lines of the 3 x 3 figure would cross this circle, so they run on to four
    xq = ps[0] + 7.0
    SQL = [("DAS,", YT - 1.8 - 0.18 * FN), ("squared error", YT + 1.8 + 0.70 * FN), ("aimed at T:", YT + 1.8 + 0.70 * FN + 7.4),
           (f"{SQ:.2f} T", YT + 1.8 + 0.70 * FN + 14.8)]
    for t_, y_ in SQL:
        o += T(xq, y_, t_, FN, C["das"])
        assert clear_of_circle(Bp, box_(xq, y_, t_), True, 1.6), ("(g): the squared error's words meet the circle", t_)
    o += base(Bp, False) + source(S, False)
    P_["g"] = o

    # (h) the angle sets the circle: the paper's quartiles and median, at the same scale as the rest; the widest circle needs
    # more than a card, so (h)'s card is the row's widest, and the circle may use its padding
    o = tname(Bp)
    CIR = []
    for a, col in zip(ANG, (C["gray"], C["tgray"], C["gray"])):           # the median's circle and top in the top's colour
        c_ = math.cos(math.radians(a)); l_ = HT / c_
        dv = (l_ * math.sin(math.radians(a)), l_ * c_)
        CIR.append(dict(a=a, col=col, dv=dv, cen=(Bp[0] + dv[0] / 2, Bp[1] - dv[1] / 2), r=l_ / 2, top=top_of(c_),
                        tp=(Bp[0] + dv[0] / 2, Bp[1] - top_of(c_) * HT), sw=1.5 if col == C["tgray"] else 0.7))
    o += level(Bp, 1, Bp[0] + CIR[-1]["dv"][0])                             # T's level, through the three sources
    for cr in CIR:
        o += circle(Bp, cr["col"], cr["sw"], dv=cr["dv"])
    for cr in CIR:
        o += circ(*cr["tp"], 1.9, cr["col"]) + circ(Bp[0] + cr["dv"][0], Bp[1] - cr["dv"][1], 1.5, C["net"])
    o += up(Bp) + circ(*Bp, 2.3, C["gray"])
    # each circle's words in its own ring, inside it and outside the smaller circles, so that no two circles' words share a
    # ring: its ceiling just under its top, the point it names, and its angle under T's level, centred in the ring's room
    # there, by its source
    c1, c2, c3 = CIR
    HB = []                                                                  # (label, box, inside, outside)
    y1_ = YT + 2.6 + 0.70 * FT                                               # the angles' baseline: box top 2.6 under T's level
    for i, cr in enumerate(CIR):
        ins, outs = CIR[i:], CIR[:i]
        def ok(bx):
            return (all(clear_of(c_["cen"], c_["r"] - c_["sw"] / 2, bx, True) for c_ in ins)
                    and all(clear_of(c_["cen"], c_["r"] + c_["sw"] / 2, bx, False) for c_ in outs))
        top_ = f"{cr['top']:.1f} T"
        yv = next((y_ for y_ in np.arange(cr["tp"][1] + 1.9 + 1.6 + 0.70 * FT, YT - 1.6 - 0.18 * FT, 0.25)
                   if ok(box_(cr["tp"][0], y_, top_, FT, 600, "middle"))), None)
        assert yv is not None, ("(h): no room for a ceiling under its top", cr["a"])
        o += T(cr["tp"][0], yv, top_, FT, cr["col"], anchor="middle", weight=600)
        HB.append((top_, box_(cr["tp"][0], yv, top_, FT, 600, "middle"), ins, outs))
        ang = f"{cr['a']:.1f}\u00b0"
        xs = [x_ for x_ in np.arange(Bp[0], Bp[0] + cr["dv"][0], 0.25) if ok(box_(x_, y1_, ang, FT, 600, "middle"))]
        assert xs, ("(h): no room for an angle in its ring", cr["a"])
        xa = (min(xs) + max(xs)) / 2
        o += T(xa, y1_, ang, FT, cr["col"], anchor="middle", weight=600)
        HB.append((ang, box_(xa, y1_, ang, FT, 600, "middle"), ins, outs))
    for t_, bx, ins, outs in HB:
        for cr in ins:
            assert clear_of(cr["cen"], cr["r"] - cr["sw"] / 2, bx, True), ("(h): a label meets its circle", t_, cr["a"])
        for cr in outs:
            assert clear_of(cr["cen"], cr["r"] + cr["sw"] / 2, bx, False), ("(h): a label meets a circle", t_, cr["a"])
        assert bx[1] > YT + 1.6 or bx[3] < YT - 1.6, ("(h): a label meets T's level", t_)
    P_["h"] = o

    # ---- the cards: one grid. Each panel's ink is measured around BJ; BX is the base's x in every card (the widest ink left of
    # the base, plus the padding), BY its y (the tallest ink over it); a card is as wide as its panel's ink right of the base
    # needs, the row's remaining width shared out; (h) takes what its row leaves.
    pad, gap = CARD["pad"], CARD["gap"]
    keys = list("abcdefgh")
    masks = dict(zip(keys, _ink("fig_guide_c", W, 300.0, [b + P_[k] for k in keys])))
    px_ = 300 / 72
    ink = {}
    for k, m in masks.items():
        r_, c_ = np.flatnonzero(m.any(axis=1)), np.flatnonzero(m.any(axis=0))
        ink[k] = (BJ[0] - c_[0] / px_, (c_[-1] + 1) / px_ - BJ[0], BJ[1] - r_[0] / px_, (r_[-1] + 1) / px_ - BJ[1])   # left, right, up, down
    BX = pad + max(ink[k][0] for k in "abcdefg")
    BY = pad + max(ink[k][2] for k in "abcdefg")
    assert ink["h"][0] <= BX and ink["h"][2] <= BY, "(h) reaches past its card's top or left"
    wid, row1, row2 = {}, list("abcd"), list("efg")
    need = {k: BX + ink[k][1] + pad for k in keys}
    extra = W - 3 * gap - sum(need[k] for k in row1)
    assert extra >= 0, f"the first row needs {-extra:.1f} pt more than the width"
    wid.update({k: need[k] + extra / 4 for k in row1})
    wid.update({k: need[k] for k in row2})
    wid["h"] = W - 3 * gap - sum(wid[k] for k in row2)
    BXh = min(BX, wid["h"] - ink["h"][1] - 0.5)                              # (h)'s base: on the grid, unless its widest circle would
    assert BXh > BX - 6.0, f"(h)'s base would move {BX - BXh:.1f} pt left of the grid"   # then leave the figure
    H1 = BY + max(ink[k][3] for k in row1) + pad
    H2 = BY + max(max(ink[k][3] for k in row2) + pad, ink["h"][3] + 1.5)    # the widest circle may use (h)'s padding
    pos = {}
    for r_i, (row, y0, hh) in enumerate(((row1, 0.0, H1), (row2 + ["h"], H1 + gap, H2))):
        x = 0.0
        for k in row:
            pos[k] = (x, y0, wid[k], hh); x += wid[k] + gap
    out = b                                                                  # the arrowheads' defs
    out += "".join(R(x, y, w_, h_, CARD["fill"], r=CARD["r"]) for x, y, w_, h_ in pos.values())
    base_at = {k: (pos[k][0] + (BXh if k == "h" else BX), pos[k][1] + BY) for k in keys}
    # T's level, run on from (a) to (b) through the gap: from (a)'s axis to (b)'s name of T
    ya = base_at["a"][1] - HT
    out += L(base_at["a"][0] + 3.5, ya, base_at["b"][0] - 5 - tw("T", FT, 600) - 1.5, ya, C["line"], 0.5, dash="1.5 1.8")
    CLX, CLY = 8.0, 3.6                                                      # the letter's clearance from any ink (as in cards())
    for k in keys:
        x, y, w_, h_ = pos[k]
        dx, dy = base_at[k][0] - BJ[0], base_at[k][1] - BJ[1]
        out += letter(x + LETTER_AT[0], y + LETTER_AT[1], k) + f'<g transform="translate({dx:.2f},{dy:.2f})">{P_[k]}</g>'
        # the letter's room, in the panel's own coordinates on its measuring page, must hold no ink
        lx0, lx1 = x + pad - 1.0 - dx, x + pad + tw(k, FS["letter"], 700) + CLX - dx
        ly0, ly1 = y + pad - 1.0 - dy, y + LETTER_AT[1] + CLY - dy
        m = masks[k]
        assert not m[max(0, int(ly0 * px_)):int(math.ceil(ly1 * px_)), max(0, int(lx0 * px_)):int(math.ceil(lx1 * px_))].any(), \
            f"({k}): ink in its letter's room"
        assert base_at[k][0] - ink[k][0] >= x - 1e-6 and base_at[k][0] + ink[k][1] <= x + w_ + 1e-6, f"({k}) leaves its card"
        assert base_at[k][1] - ink[k][2] >= y - 1e-6 and base_at[k][1] + ink[k][3] <= y + h_ + 1e-6, f"({k}) leaves its card"
    Hfig = H1 + gap + H2
    print(f"fig_guide_c: one scale, {HJ} pt per T; base at ({BX:.1f}, {BY:.1f}) in every card ((h): {BXh:.1f}); cards "
          + ", ".join(f"{k} {pos[k][2]:.1f}" for k in keys) + f"; rows {H1:.1f} and {H2:.1f}; height {Hfig:.1f}")
    render("fig_guide_c", W, round(Hfig, 2), out, OUT)
print(f"fig_guide_c: theta {math.degrees(TH):.1f}; top {TOP:.2f}, bottom {BOT:.2f}; CE {CE:.2f}, sq {SQ:.2f}; quartile tops "
      f"{[round(top_of(math.cos(math.radians(a))), 2) for a in ANG]}")
