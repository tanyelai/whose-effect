"""A prototype of the visual guide's first figure (fig:guidea) for the current version: the same content as fig_guide_a.py, drawn as
one row of small node graphs, each copy one step, only what changes highlighted.

(a)-(c) The network of fig_guide_a's schematic, as dots: the four words a cell patches (sweet, I, cherished, is; the words between
not drawn, "..."), four layer rows with layer 2 marked, and the readout at the last word, with its arrow up to the answer. Edges
are the model's dependencies: a state at the next drawn layer depends on the same and earlier positions (same position, the
residual stream: slightly stronger; earlier positions, attention: lighter), and the readout on the top state at the last word.
Under the changed words, the source run's words in blue. One encoding in the three panels: a base-run state is a white dot with
a grey ring; a patched state is filled blue (the source run's state); a state the patch reaches but the base run still feeds,
a dashed blue ring; a state that only the patch feeds (it has become the source run's), a light blue dot with a blue ring. An
edge is blue when it leaves a patched state or one that has become the source run's, grey otherwise, so a grey path from the
bottom to the answer is a path around the patch.
  (a) one state patched, "sweet" at layer 2: G = 0.50 T, grey paths go around it;
  (b) all of layer 2 patched: G = T, no grey path reaches the answer; under the words, each layer-2 state's G alone;
  (c) the readout alone patched: G = T.
(d) Inside the readout, the answer upright (as fig_guide_c's first step): the base run at 0, whole-state patching at T, cross-
entropy DAS at 2.98 T (d's part), and the rest, which takes it back to T (-1.98 T).
Every number is a mean over the task's 100 test pairs, from the map (experiments/results/inside/inside_Qwen2.5-0.5B_sentiment_movie.json),
with fig_guide_a.py's assertions.
Usage: python -I paper/scripts/fig_guide_a_nodes.py [--out=<dir>]   (current version only: it draws in svgfig's current system)
"""
import json
import sys
from pathlib import Path

import numpy as np

if "--current" not in sys.argv:                                                 # a figure of the current version only: svgfig's cards, letters, tint
    sys.argv.append("--current")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata  # noqa: E402
from svgfig import CARD, NODE, PATCH, P, C, FS, L, TEXTW, T, arrows, circ, patch, patch_markers, patch_path, path, pend, pstart, render, state, tw  # noqa: E402
from svgfig import stub as stub_state  # noqa: E402

OUT = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--out=")), str(figdata.ROOT / "paper/figures"))
# ---- the data and fig_guide_a.py's assertions
MODEL, GROUP, TASK = "Qwen2.5-0.5B", "sentiment_templates", "sentiment_movie"
MAP = json.load(open(figdata.ROOT / f"experiments/results/inside/inside_{MODEL}_{TASK}.json"))
cell = {(c["layer"], c["region"]): c for c in MAP["cells"]}
RO = max(L_ for L_, _ in cell)                                               # the readout: the last state, at the last word
LAST = max(r for _, r in cell)
own = lambda L_, r: cell[(L_, r)]["mean_T"]["own_normal"]  # noqa: E731
das = lambda L_, r: float(np.mean([cell[(L_, r)]["mean_T"][f"das_ce_s{s}_normal"] for s in range(3)]))  # noqa: E731
TM = float(cell[(RO, LAST)]["T_test"])
COPIES = [(1, own(3, 1), "whole"), (2, own(RO, LAST), "whole"), (3, das(RO, LAST), "dir")]
VERB3 = own(3, 3)
ROW2 = [own(3, 1), own(3, 2), own(3, 3), own(3, 4)]                          # sweet, I, cherished, is
assert MAP["n_test"] == 100 and abs(COPIES[1][1] - 1) < 1e-6, "the readout is a complete cut: the whole copy is T"
ZM = np.load(figdata.ROOT / f"experiments/results/inside/inside_{MODEL}_{TASK}.npz")
ZR = np.load(figdata.ROOT / f"experiments/results/readout/readout_{MODEL}_m_{GROUP}.npz")
assert np.abs(ZM[f"L{RO}r{LAST}/e/own_normal"].astype(float) - ZR[f"{TASK}/T"].astype(float)).max() < 1e-3, "not T on every pair"
assert (round(COPIES[0][1], 2), round(VERB3, 2), round(COPIES[2][1], 2), round(TM, 2)) == (0.50, 0.49, 2.98, 5.06), "a number the guide's text states has changed"
row = json.load(open(figdata.ROOT / f"experiments/data/{MODEL}/{GROUP}/{TASK}/test.json"))[0]
clean = lambda w: w.replace("<|endoftext|>", "").replace("\n", "")  # noqa: E731
wb, ws = [clean(w) for w in row["base"]], [clean(w) for w in row["src"]]
ab, asrc = row["base_label"].strip(), row["src_label"].strip()
DIFF = [i for i, (a, b_) in enumerate(zip(wb, ws)) if a != b_]
assert DIFF == [1, 3] and (ab, asrc) == ("great", "terrible"), (DIFF, ab, asrc)
G_, E_ = COPIES[1][1], COPIES[2][1]
fmt0 = lambda v: f"{v:.2f}" if abs(v) > 0.005 else "0"  # noqa: E731     a state's value as fig_guide_a prints it

W = TEXTW
FW = FS["tick"]                                                              # the words and the small labels
b = arrows(("an", C["net"]), ("ag", C["gray"]), ("ad", C["das"]), ("ak", C["ink"]), size=3.6) + patch_markers()

# ---- the network: four columns (sweet, I, cherished, is), close enough for five cards in the width; under a column only the
#      words that change (the base run's in (a), the source run's on the source card), as far apart as two words need
BASE = [wb[1].strip(), wb[2].split()[-1], wb[3].strip(), wb[4].split()[-1]]  # each region's last word: sweet, I, cherished, is
SRC = {0: ws[1].strip(), 2: ws[3].strip()}                                  # the source run's words where they differ
assert BASE == ["sweet", "I", "cherished", "is"] and SRC == {0: "vile", 2: "hated"}, (BASE, SRC)
GAPW = 2.0                                                                   # between two words' advances: more than a space (1.5 pt)
WD = [max(tw(BASE[i], FW, 600 if i in SRC else 400), tw(SRC.get(i, ""), FW, 600)) for i in range(4)]   # a column's widest word
xs_ = {0: 0.0}
for i in range(1, 4):                                                        # the columns as far apart as their words need: uneven,
    xs_[i] = xs_[i - 1] + max((WD[i - 1] + WD[i]) / 2 + GAPW, 10.0)          # the room goes where "cherished" is
NRAD, RP = NODE["r"], 17.0                                                         # a state's dot; the rows' pitch
NR = 4                                                                       # four layer rows; the readout above them, at "is"
LAYER = 1                                                                    # layer 2, the second row drawn
BANDX = 1.2                                                                  # (b)'s band: its margin beside the outer dots (1.8 over and under)
AT = {}                                                                      # each panel's states, where it draws them


def graph(key, x0, y0, patched, value, source=False, words=None, row_lab=False, alone=False, stub=None):
    """The network at (x0, y0) (the readout's row). source: the source run, every state its own (light blue); otherwise the base
    run with the states in `patched` patched. Its answer's value beside the arrow up from the readout."""
    X = {i: x0 + xs_[i] for i in range(4)}
    Y = {r: y0 + (NR - r) * RP for r in range(NR + 1)}                       # rows 0..3 the layers drawn, row 4 the readout
    AT[key] = (X, Y)
    nodes = [(i, r) for r in range(NR) for i in range(4)] + [(3, NR)]
    pred = {n: [] for n in nodes}
    edges = []
    for r in range(NR - 1):
        for i in range(4):
            for j in range(i, 4):
                edges.append(((i, r), (j, r + 1))); pred[(j, r + 1)].append((i, r))
    for i in range(4):                                                       # the readout attends to every position of the layer below
        edges.append(((i, NR - 1), (3, NR))); pred[(3, NR)].append((i, NR - 1))
    fed = {}                                                                 # fed by the base run: a path from the input avoiding the patch
    for n in sorted(nodes, key=lambda n_: n_[1]):
        fed[n] = n not in patched and (n[1] == 0 or any(fed[p] for p in pred[n]))
    reach = set(patched)                                                     # reached by the patch
    for n in sorted(nodes, key=lambda n_: n_[1]):
        if any(p in reach for p in pred[n]):
            reach.add(n)
    became = {n for n in reach if n not in patched and not fed[n]}          # only the patch feeds it: the source run's state
    reached = {n for n in reach if n not in patched and fed[n]}
    blue_src = set(patched) | became
    o = ""
    if stub == "band":                                                       # (b): the patched layer as one band, the patch into it
        o += f'<rect x="{X[0] - NRAD - BANDX:.2f}" y="{Y[LAYER] - NRAD - 1.8:.2f}" width="{X[3] - X[0] + 2 * NRAD + 2 * BANDX:.2f}" ' \
             f'height="{2 * NRAD + 3.6:.2f}" rx="2" fill="{C["netl"]}" opacity="0.8"/>'
    for blue in (False, True):                                               # grey edges first, the patch's over them
        for (a, c_) in edges:
            if (a in blue_src) != blue:
                continue
            o += path(X[a[0]], Y[a[1]], X[c_[0]], Y[c_[1]], residual=a[0] == c_[0], col=C["net"] if blue else None)
    for n in nodes:
        kind = ("source" if source else "patched" if n in patched else "became" if n in became else "reached" if n in reached
                else "base")
        o += state(X[n[0]], Y[n[1]], kind)
    full = source or (3, NR) in blue_src                                     # the readout's arrow up to the answer, its value beside it
    o += L(X[3], Y[NR] - NRAD - 0.8, X[3], Y[NR] - NRAD - 11.0, C["net"] if full else C["gray"], 0.8, marker="an" if full else "ag")
    o += T(X[3] - 4.5, Y[NR] - 8.0, value, FS["axis"], C["net"], anchor="end", weight=600)
    if row_lab:                                                              # the rows named once, right of the last column
        o += T(X[3] + NRAD + 3.0, Y[LAYER] + 2.1, "layer 2", FW, C["muted"])
        o += T(X[3] + NRAD + 3.0, Y[NR] + 2.1, "readout", FW, C["muted"])
    yw = Y[0] + NRAD + 8.0
    for i in range(4):                                                       # every column's word; the source run's under the changed
        o += T(X[i], yw, BASE[i], FW, C["ink"] if i in SRC else C["muted"], anchor="middle", weight=600 if i in SRC else 400)
        if i in SRC:
            o += T(X[i], yw + 8.4, SRC[i], FW, C["net"], anchor="middle", weight=600)
    if alone:                                                                # (b): each layer-2 state patched alone, as v1 gives it
        o += T((X[0] + X[3]) / 2, yw + 16.0, "each alone", FW, C["muted"], anchor="middle")
        for i in range(4):
            o += T(X[i], yw + 23.6, fmt0(ROW2[i]), FW, C["net"], anchor="middle", weight=600)
    if source:                                                               # the patch's first leg, on this card: out of the state at
        sx, sy, r = X[0], Y[LAYER], 3.0                                      # layer 2 to the left, down past the words, along the bottom
        xl, yb = sx - WD[0] / 2 - 2.2, yw + 8.4 + 4.5                       # left of the first column's words, under them
        xe = X[3] + NRAD + 3.0 + max(tw("layer 2", FW), tw("readout", FW))   # to the card's drawing's right end (the gap's leg: patch_line)
        AT["route"] = (xe, yb)
        o += P(f"M{sx - NRAD - 0.5:.2f},{sy:.2f} H{xl + r:.2f} Q{xl:.2f},{sy:.2f} {xl:.2f},{sy + r:.2f} V{yb - r:.2f} "
               f"Q{xl:.2f},{yb:.2f} {xl + r:.2f},{yb:.2f} H{xe:.2f}", C["net"], PATCH["w"])
    if stub == "band":                                                       # a stub: the source run's state, just outside the graph
        xs0 = X[0] - NRAD - BANDX - 6.0
        o += stub_state(xs0, Y[LAYER]) + patch(xs0 + NODE["stub"] + 0.6, Y[LAYER], X[0] - NRAD - BANDX + 0.2, Y[LAYER], into=False)
    elif stub == "readout":
        xs0 = X[3] - 19.0
        o += stub_state(xs0, Y[NR]) + patch(xs0 + NODE["stub"] + 0.6, Y[NR], X[3], Y[NR])
    return o


Y0 = 40.0                                                                    # every panel drawn here; svgfig.cards places it
b += pstart("_src") + graph("_src", 40.0, Y0, set(), "T", source=True,
                            row_lab=True) + pend()
b += pstart("a") + graph("a", 40.0, Y0, {(0, LAYER)}, f"G = {COPIES[0][1]:.2f} T") + pend()
b += pstart("b") + graph("b", 40.0, Y0, {(i, LAYER) for i in range(4)}, "G = T", alone=True, stub="band") + pend()
b += pstart("c") + graph("c", 40.0, Y0, {(3, NR)}, "G = T", stub="readout") + pend()


def patch_line(pos):
    """The patch into (a): from the source run's state ("vile" at layer 2) out of its graph on the left, under its words, through
    the gap between the cards and into (a)'s state ("sweet" at layer 2) from the side; one blue line, a filled head."""
    (xe, yb), (Xa, Ya) = AT["route"], AT["a"]
    xe, yb = xe + pos["_src"]["dx"], yb + pos["_src"]["dy"]                 # where the first leg ends, on the source card
    ax_, ay = Xa[0] + pos["a"]["dx"], Ya[LAYER] + pos["a"]["dy"]
    xg = pos["_src"]["x"] + pos["_src"]["w"] + CARD["gap"] / 2               # the middle of the gap
    assert yb < pos["_src"]["y"] + pos["_src"]["h"] - 1.5 and ay < yb, "the patch's route leaves the source card"
    r = 3.0
    d = (f"M{xe:.2f},{yb:.2f} H{xg - r:.2f} Q{xg:.2f},{yb:.2f} {xg:.2f},{yb - r:.2f} V{ay + r:.2f} "
         f"Q{xg:.2f},{ay:.2f} {xg + r:.2f},{ay:.2f} H{ax_ - NRAD - 1.2:.2f}")
    return patch_path(d)


# ---- (d) inside the readout: the answer upright, the states at their answers; d's part past T, the rest back to it
TD = 29.0                                                                    # points per T
AX, AY = 60.0, Y0 + 108.0                                                    # the axis's x and its 0
yv = lambda v: AY - TD * v  # noqa: E731
o = L(AX, AY + 2.0, AX, yv(3.3), C["grayl"], 1.0)
for v, t_ in ((0, "0"), (1, "T"), (2, "2T"), (3, "3T")):
    o += L(AX - 2.0, yv(v), AX, yv(v), C["gray"], 0.6)
    o += T(AX - 4.0, yv(v) + 2.1, t_, FS["tick"], C["ink"] if v == 1 else C["muted"], anchor="end", weight=600 if v == 1 else 400)
xo, xg = AX + 4.5, AX + 9.0                                                  # d's part (orange), the rest (grey), beside the axis
o += L(xo, yv(0) - 1.0, xo, yv(E_) + 1.2, C["das"], 1.1, marker="ad")
o += L(xg, yv(E_) - 0.4, xg, yv(G_) - 1.2, C["gray"], 1.1, marker="ag")
o += circ(AX, yv(0), 2.4, C["gray"]) + circ(AX, yv(G_), 2.6, C["net"]) + circ(AX, yv(E_), 2.6, C["das"])
LX = AX + 11.5
LN = 7.4 / TD                                                                # a line, in T
for v, t_, col, wt in ((E_ + LN, "DAS,", C["das"], 600), (E_, "cross-", C["das"], 600), (E_ - LN, "entropy", C["das"], 600),
                       (E_ - 2 * LN, "d's part:", C["das"], 400), (E_ - 3 * LN, f"+{E_:.2f} T", C["das"], 400),   # at its head, stacked
                       ((E_ + G_) / 2 - LN / 2, "the rest:", C["tgray"], 400), ((E_ + G_) / 2 - 3 * LN / 2, f"−{E_ - G_:.2f} T", C["tgray"], 400),
                       (G_, "whole-", C["net"], 600), (G_ - LN, "state", C["net"], 600), (G_ - 2 * LN, "patching", C["net"], 600),   # at T,
#                                                                              broken as "cross-entropy" is, so (a)-(c) fit at one origin
                       (0.0, "base", C["muted"], 400), (-LN, "run", C["muted"], 400)):
    o += T(LX, yv(v) + 2.1, t_, FW, col, weight=wt)
b += pstart("d") + o + pend()

render("fig_guide_a_nodes", W, 260.0, b, OUT, cards_=dict(rows=[["_src", "a", "b", "c", "d"]], vlink=[("_src", "a", "b", "c")],
                                                         hlink=[("a", "b", "c")], overlay=patch_line))   # (a)-(c): one grid origin,
#                                                                              the graph at one place in each card, so its columns line up
print(f"fig_guide_a_nodes: G {COPIES[0][1]:.2f} (layer 2, sweet), layer 2 alone {[fmt0(v) for v in ROW2]}, readout G {G_:.2f}, "
      f"DAS {E_:.2f}, rest {G_ - E_:.2f}")
