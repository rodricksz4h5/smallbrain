"""Charts for the report and the video. Edit the two lists when final numbers arrive.  python tools/charts.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
STAGES = [("Untrained Qwen3-1.7B", .282), ("Qwen3.5-2B, given types only", .240), ("Round 2B: varied data", .499), ("Round 2B + voting", .598), ("Round 4A + voting", .675), ("Round 5 + voting", .693), ("Round 8 + voting (final)", .714)]
VOTES = {"Round 2B": ([1, 4, 8, 12, 16, 20, 24], [.495, .560, .598, .609, .619, .625, .626]), "Round 4A": ([1, 4, 8, 12, 16, 19], [.532, .628, .671, .699, .704, .715]), "Round 8 (final)": ([1, 4, 8, 11], [.577, .675, .714, .727])}
COL = {"Round 2B": "#257de0", "Round 4A": "#f47230", "Round 8 (final)": "#00b894"}
BLUE, INK, INK2, GRID, AXIS = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 13, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
def head(f, title, sub):
    f.text(.02, .945, title, size=17, weight="bold", va="center"); f.text(.02, .875, sub, size=12, color=INK2, va="center")
f = plt.figure(figsize=(10, 4.6), dpi=200); a = f.add_axes([.335, .06, .62, .75]); n = len(STAGES)
head(f, "Voting and learning from own attempts gave the gains", "Score on our own 1,120-puzzle test (0 to 1). Voting rows use 8 attempts")
a.set_xlim(0, .8); a.set_ylim(n - .45, -.55); f.canvas.draw(); k = a.bbox.width / .7 / (a.bbox.height / (n + .0 - .0)) * 1.0
for i, (t, v) in enumerate(STAGES):
    a.add_patch(FancyBboxPatch((.012, i - .2), v - .012, .4, boxstyle="round,pad=0,rounding_size=.008", mutation_aspect=k * .7 / .7, fc=BLUE, ec="none")); a.add_patch(Rectangle((0, i - .2), .03, .4, fc=BLUE, ec="none"))
    a.text(v + .01, i, f"{v:.3f}", va="center", size=13, weight="bold" if i == n - 1 else "normal")
a.set_yticks(range(n), [t for t, _ in STAGES]); a.set_xticks([]); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]; a.axvline(0, color=AXIS, lw=1)
f.savefig("report/figures/stages.png", facecolor="white"); plt.close(f)
f = plt.figure(figsize=(10, 4.4), dpi=200); a = f.add_axes([.075, .16, .80, .64])
head(f, "More attempts help, and training on own attempts helps more", "Score by number of attempts per puzzle; the most frequent answer wins. Our own 1,120-puzzle test")
for n, (x, y) in VOTES.items():
    a.plot(x, y, color=COL[n], lw=2, marker="o", ms=8, mec="white", mew=1.5, clip_on=False); up = "final" in n; a.text(x[-1] - (4.6 if up else -.5), y[-1] + (.022 if up else 0), f"{n}  {y[-1]:.3f}", va="center", size=12)
a.set_ylim(.45, .75); a.set_xlim(0, 25); a.set_yticks([.45, .55, .65, .75]); a.set_xticks([1, 4, 8, 12, 16, 20, 24]); a.set_xlabel("Attempts per puzzle"); a.yaxis.grid(True, color=GRID, lw=1); a.set_axisbelow(True); a.tick_params(length=0, axis="both"); a.tick_params(axis="y", colors=INK2)
[a.spines[k].set_visible(False) for k in ("top", "right", "left")]; a.spines["bottom"].set_color(AXIS); a.text(8.5, .46, "Vertical axis starts at 0.45", size=10, color=INK2)
f.savefig("report/figures/votes.png", facecolor="white"); print("ok")
