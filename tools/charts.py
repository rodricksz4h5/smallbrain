"""Charts for the report and the video. Edit the two lists when final numbers arrive.  python tools/charts.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
STAGES = [("Untrained Qwen3-1.7B, 3 examples", .328), ("Qwen3.5-2B, given types only", .240), ("Round 1: 44 puzzle types", .453), ("Round 2B: more data, 2 passes", .499), ("Round 2B + voting (8 attempts)", .601)]
VOTES = [.495, .521, .545, .558, .578, .583, .598, .601]
BLUE, INK, INK2, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 13, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
def head(f, title, sub):
    f.text(.02, .945, title, size=17, weight="bold", va="center"); f.text(.02, .875, sub, size=12, color=INK2, va="center")
f = plt.figure(figsize=(10, 4.6), dpi=200); a = f.add_axes([.335, .06, .62, .75]); n = len(STAGES)
head(f, "Varied training data and voting gave the gains", "Score on our own 1,120-puzzle test (0 to 1, higher is better)")
a.set_xlim(0, .7); a.set_ylim(n - .45, -.55); f.canvas.draw(); k = a.bbox.width / .7 / (a.bbox.height / (n + .0 - .0)) * 1.0
for i, (t, v) in enumerate(STAGES):
    a.add_patch(FancyBboxPatch((.012, i - .2), v - .012, .4, boxstyle="round,pad=0,rounding_size=.008", mutation_aspect=k * .7 / .7, fc=BLUE, ec="none")); a.add_patch(Rectangle((0, i - .2), .03, .4, fc=BLUE, ec="none"))
    a.text(v + .01, i, f"{v:.3f}", va="center", size=13, weight="bold" if i == n - 1 else "normal")
a.set_yticks(range(n), [t for t, _ in STAGES]); a.set_xticks([]); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]; a.axvline(0, color=AXIS, lw=1)
f.savefig("report/figures/stages.png", facecolor="white"); plt.close(f)
f = plt.figure(figsize=(10, 4.6), dpi=200); a = f.add_axes([.075, .15, .88, .65]); x = range(1, len(VOTES) + 1)
head(f, "Each extra attempt still helps", "Score by number of attempts per puzzle; the most frequent answer wins. Round 2B, our own test")
a.plot(x, VOTES, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=1.5, clip_on=False, solid_capstyle="round")
for i in (0, len(VOTES) - 1): a.text(i + 1, VOTES[i] + .012, f"{VOTES[i]:.3f}", ha="center", weight="bold")
a.set_ylim(.45, .63); a.set_xlim(.8, len(VOTES) + .2); a.set_yticks([.45, .5, .55, .6]); a.set_xticks(list(x)); a.set_xlabel("Attempts per puzzle"); a.yaxis.grid(True, color=GRID, lw=1); a.set_axisbelow(True); a.tick_params(length=0, axis="both"); a.tick_params(axis="y", colors=INK2)
[a.spines[s].set_visible(False) for s in ("top", "right", "left")]; a.spines["bottom"].set_color(AXIS); a.text(1, .455, "Vertical axis starts at 0.45", size=10, color=INK2)
f.savefig("report/figures/votes.png", facecolor="white"); print("ok")
