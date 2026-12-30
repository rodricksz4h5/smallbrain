"""Silent demo video (1920x1080) for the voice-over. All numbers and terminal lines come from logs/ and the final rehearsal."""
import json, os, re, subprocess, shutil, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
W, H = 1920, 1080; F = "C:/Windows/Fonts/"; f = lambda n, s: ImageFont.truetype(F + n, s); R = lambda s: f("segoeui.ttf", s); B = lambda s: f("segoeuib.ttf", s); M = lambda s: f("consola.ttf", s)
INK, SUB, BLUE, GRN, RED, LINE = "#191919", "#666666", "#257de0", "#008a17", "#c8322f", "#e7e7e7"; D = ".cache/vid"; shutil.rmtree(D, ignore_errors=True); os.makedirs(D); L = []; k = [0]
cur = [1]; SEC = {1: 8, 2: 14, 3: 19, 4: 19, 5: 17, 7: 15, 8: 11, 9: 8, 10: 11, 11: 19, 12: 13}; ORDER = [1, 2, 3, 11, 4, 5, 7, 6, 8, 9, 12, 10]
PART = {2: "1  The problem", 3: "1  The problem", 11: "2  What we did differently", 4: "2  What we did differently", 5: "2  What we did differently", 7: "2  What we did differently", 12: "3  Results", 10: "3  Results"}
def add(im, sec): p = f"{D}/{k[0]:04d}.png"; im.save(p); L.append((cur[0], p, SEC.get(cur[0], sec))); k[0] += 1
def page(title, n):
    cur[0] = n
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); d.rectangle([0, 0, 18, H], fill=BLUE); d.text((110, 34), "PART " + PART[n], font=B(28), fill=BLUE); d.text((110, 80), title, font=B(64), fill=INK); d.text((110, H - 70), "Team BlindSpot  ·  Small Brain, Big Reasoning", font=R(26), fill=SUB); return im, d
def wrap(d, t, font, w):
    o = []
    for para in t.split("\n"):
        c = ""
        for x in para.split(" "):
            if d.textlength((c + " " + x).strip(), font=font) > w and c: o.append(c); c = x
            else: c = (c + " " + x).strip()
        o.append(c)
    return o
def para(d, x, y, t, font, w, fill=INK, gap=1.38):
    for l in wrap(d, t, font, w): d.text((x, y), l, font=font, fill=fill); y += int(font.size * gap)
    return y
G = {}
for l in open("logs/final_rehearsal_r5a/generations.jsonl", encoding="utf-8"): g = json.loads(l); G.setdefault(g["id"], []).append(g)
Q = {x["id"]: x for x in map(json.loads, open("bench/final.jsonl", encoding="utf-8"))}["f00134"]; T = sorted(G["f00134"], key=lambda g: g["sample"]); an = lambda t: t[t.rfind("ANSWER:") + 7:].strip() if "ANSWER:" in t else "no answer"
# 1 title
im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); d.rectangle([0, 0, W, 26], fill=BLUE); d.text((140, 330), "Small Brain, Big Reasoning", font=B(104), fill=INK); d.text((144, 480), "A 1.88-billion-parameter model that learns from its own mistakes", font=R(50), fill=SUB); d.text((144, 620), "Team BlindSpot", font=B(56), fill=BLUE); d.text((144, 710), "Innov-AI-tion 2027", font=R(40), fill=SUB); add(im, 10)
# 2 task
im, d = page("The task", 2); y = 250
for a, b in (("At most 2.0 billion parameters", "Ours: 1,881,825,088, the text part of Qwen3.5-2B"), ("No solvers, no code, no internet", "The model itself must write the answer"), ("Harder puzzles and new puzzle types", "Memorising the training data is not enough")):
    d.ellipse([112, y + 18, 136, y + 42], fill=BLUE); d.text((170, y), a, font=B(48), fill=INK); d.text((170, y + 68), b, font=R(40), fill=SUB); y += 200
add(im, 15)
# 3 test
im, d = page("First, we measured the right thing", 3); y = para(d, 110, 220, "We built our own test of 1,120 puzzles. 480 of them come from 12 types that we never train on.", R(42), 1650)
d.text((110, y + 50), "Our first attempt trained only on the given puzzle types:", font=B(42), fill=INK); y += 150
for n, a, b, c in (("Seen types", .281, .466, GRN), ("New types", .319, .135, RED)):
    d.text((110, y + 6), n, font=R(42), fill=INK)
    for j, (v, col, lab) in enumerate(((a, "#c2c2c2", "before"), (b, c, "after"))): yy = y + j * 66; d.rectangle([430, yy, 430 + v * 1900, yy + 48], fill=col); d.text((450 + v * 1900, yy - 4), f"{v:.0%}  {lab}", font=R(38), fill=INK)
    y += 200
d.text((110, y + 10), "Better at what it had seen, worse at anything new.", font=B(44), fill=INK); add(im, 20)
# 4 stages
im, d = page("Four training stages", 4)
for i, (t, h, b) in enumerate((("1", "Varied lessons", "13,593 worked solutions over 44 puzzle types. Some from a larger open model, kept only if the answer was right. Some written by our own code."), ("2", "Learn from own attempts", "The model tries 11,352 new puzzles, 8 times each. We pair a right and a wrong attempt at the same puzzle."), ("3+4", "Do it again, twice", "12,212 more puzzles, each time starting from the improved model. The last stage used mostly harder puzzles."))):
    x = 110 + i * 590; d.rounded_rectangle([x, 240, x + 540, 800], 18, outline="#c2c2c2", width=3); d.text((x + 36, 270), t, font=B(84), fill=BLUE); para(d, x + 36, 400, h, B(42), 480); para(d, x + 36, 480 if i != 1 else 530, b, R(34), 470, SUB)
d.text((110, 860), "The goal: not only able to solve a puzzle, but able to solve it every time.", font=B(42), fill=INK); add(im, 24)
# 5 pair
im, d = page("Learning from a right and a wrong attempt", 5); y = para(d, 110, 200, Q["question"].replace(" Answer with just the integer.", ""), M(32), 1700)
good, bad = T[0]["text"], next(g["text"] for g in T if an(g["text"]) == "40")
for x, t, tag, c in ((110, good, "Right attempt", GRN), (980, bad, "Wrong attempt", RED)):
    d.rounded_rectangle([x, 500, x + 820, 985], 14, outline=c, width=4); d.text((x + 28, 512), tag, font=B(36), fill=c); ls = wrap(d, t, M(25), 760); ls = ls if len(ls) <= 12 else ls[:9] + ["..."] + ls[-2:]
    for i, l in enumerate(ls): d.text((x + 28, 568 + i * 33), l, font=M(25), fill=INK)
d.text((1300, 340), "A real puzzle from our final test,", font=R(30), fill=SUB); d.text((1300, 380), "shown to explain the idea", font=R(30), fill=SUB); add(im, 20)
# 6 terminal
log = open("logs/final_l4_r8a/log.txt", encoding="utf-8", errors="replace").read().split("\n"); keep = [l.strip()[:118] for l in log if re.match(r"\[vllm\] round (0|1|2|5|10|17|22) |no time for", l.strip())]
wrote = "wrote predictions.csv: 1926/1988 non-empty answers, 23 rounds with vllm, total 4788s"; cmd = "python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/"; val = ["$ python validate.py out/predictions.csv test_inputs.jsonl out/generations.jsonl", "rows=1988 expected=1988 empty_answers=62", "VALID"]
def term(lines, sec):
    cur[0] = 6
    im = Image.new("RGB", (W, H), "#16181c"); d = ImageDraw.Draw(im); d.text((60, 36), "Full run: 1,988 puzzles, model downloads off, one L4 GPU", font=B(38), fill="#efefef"); d.text((60, 92), "Real output, some lines left out, sped up (the run took 80 minutes)", font=R(30), fill="#9c9c9c")
    for i, l in enumerate(lines): d.text((60, 170 + i * 54), l, font=M(31), fill="#7fd48a" if l in ("VALID",) else "#8ab8f5" if l.startswith("$") else "#dcdcdc")
    add(im, sec)
for n in range(0, len(cmd) + 1, 6): term(["$ " + cmd[:n] + "_"], .12)
S = ["$ " + cmd]; term(S, 1.2)
for l in keep[:-1] + [keep[-1], wrote]: S.append(l); term(S, 1.45)
for i, l in enumerate(val): S.append(l); term(S, 1.0 if i < 2 else 5)
# 7 vote
im, d = page("More time for the hard puzzles", 7)
F8 = {}
for l in open("logs/final_l4_r8a/generations.jsonl", encoding="utf-8"):
    g = json.loads(l)
    if g["id"] in ("f00010", "f00134"): F8.setdefault(g["id"], []).append(g)
for y, pid, right, lab, end in ((210, "f00010", "8", "An easy puzzle: the answers agree, so it stops early", ""), (560, "f00134", "32", "A harder one: the answers disagree, so it keeps trying", "")):
    d.text((110, y), lab, font=B(42), fill=INK)
    for i, g in enumerate(sorted(F8[pid], key=lambda g: g["sample"])):
        a = an(g["text"]); x = 110 + i * 240; c = GRN if a == right else RED if a != "no answer" else "#9c9c9c"; d.rounded_rectangle([x, y + 75, x + 210, y + 225], 16, outline=c, width=5); d.text((x + 105, y + 150), a if a != "no answer" else "ran out\nof space", font=B(70) if a != "no answer" else R(32), fill=c, anchor="mm", align="center"); d.text((x + 105, y + 255), f"attempt {i + 1}", font=R(28), fill=SUB, anchor="mm")
para(d, 110, 900, "The most common answer wins. The code only compares the model's own answers. It never reads or solves the puzzle.", R(38), 1700, SUB); add(im, 17)
# 8, 9 charts
for p, s in (("stages", 14), ("votes", 11)):
    cur[0] = 8 if p == "stages" else 9
    im = Image.new("RGB", (W, H), "white"); c = Image.open(f"report/figures/{p}.png"); w = 1760; c = c.resize((w, int(c.height * w / c.width)), Image.LANCZOS); im.paste(c, (80, (H - c.height) // 2)); add(im, s)
# 10 result
im, d = page("Final result", 10); d.text((110, 220), "0.730", font=B(190), fill=BLUE); para(d, 700, 260, "on 1,988 final puzzles of our own\n(untrained Qwen3-1.7B on our first test: 0.28)", R(44), 1100)
for i, (a, b) in enumerate((("Seen types", "85%"), ("Harder", "59%"), ("New types", "77%"))): x = 110 + i * 560; d.text((x, 520), b, font=B(100), fill=INK); d.text((x, 650), a, font=R(42), fill=SUB)
para(d, 110, 790, "Still hard: long coding and scheduling puzzles.\nThese are our own tests, not the official score.", R(42), 1700, INK); add(im, 13)
def three(title, n, items):
    im, d = page(title, n); y = 215
    for i, (a, b) in enumerate(items):
        d.ellipse([110, y + 4, 180, y + 74], fill=BLUE); d.text((145, y + 39), str(i + 1), font=B(42), fill="white", anchor="mm"); d.text((215, y), a, font=B(44), fill=INK); para(d, 215, y + 62, b, R(36), 1560, SUB); y += 196
    add(im, 15)
three("Unique features", 11, (("It learns from its own right AND wrong attempts", "We compare two attempts at the same puzzle, so the model learns to be reliable, not only able."), ("We tested on puzzle types it never trained on", "480 of our 1,120 test puzzles. This stopped us from building a model that only memorises."), ("It spends time where it is unsure", "Easy puzzles stop after a few attempts. Puzzles whose answers disagree get up to 23."), ("We learned from our failures", "Lessons we wrote by hand did not help. Learning from its own attempts did, three times.")))
three("Merits and selling points", 12, (("Small and private", "1.88 billion parameters. Built to run without internet on one 16 GB GPU."), ("Reliable", "If the fast engine fails, a backup takes over. Six failure cases are tested."), ("Reproducible", "Training data, code, settings, logs and file fingerprints are all in the repository."), ("Honest", "The final score comes from 1,988 separate puzzles, not our everyday test.")))
L = [(p, s) for g in ORDER for c, p, s in L if c == g]; tot = sum(s for _, s in L); L[-1] = (L[-1][0], round(L[-1][1] + 179 - tot, 2)); print("last slide", L[-1][1])
tot = sum(s for _, s in L); open(f"{D}/l.txt", "w").write("".join(f"file '{os.path.abspath(p)}'\nduration {s}\n".replace("\\", "/") for p, s in L) + f"file '{os.path.abspath(L[-1][0])}'\n".replace("\\", "/")); print("seconds", round(tot, 1), "log lines", len(keep)); assert 178 < tot < 179.5 and L[-1][1] >= 7
r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{D}/l.txt", "-vf", "fps=15,format=yuv420p", "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-t", str(round(tot, 1)), "report/demo_silent.mp4"], capture_output=True, text=True); print(r.stderr[-500:], os.path.getsize("report/demo_silent.mp4") >> 10, "KB")
t = 0; big = [(p, s) for p, s in L if s >= 10]
