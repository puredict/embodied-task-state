"""Render the README figures and a symbolic video from released data.

Figures need only Python's standard library. The optional video needs Pillow and
imageio-ffmpeg: python3 -m pip install '.[visuals]'. No model or robot is used.
"""

from __future__ import annotations

import csv
import html
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

BG = "#0a1020"
PANEL = "#111c32"
LINE = "#273653"
TEXT = "#f3f7ff"
MUTED = "#a8b8d5"
CYAN = "#4de0e8"
PURPLE = "#aa8bff"
AMBER = "#ffca75"
GREEN = "#67e3b0"
RED = "#ff8495"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def svg_start(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">',
        '<defs><linearGradient id="bg" x2="1" y2="1"><stop stop-color="#101d36"/><stop offset="1" stop-color="#080d19"/></linearGradient>'
        '<filter id="glow"><feGaussianBlur stdDeviation="8"/></filter>'
        '<marker id="arrow" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto"><path d="M0 0 L9 4.5 L0 9" fill="#7386a7"/></marker></defs>',
        f'<rect width="{width}" height="{height}" fill="url(#bg)"/>',
        '<style>text{font-family:Inter,Arial,sans-serif} .small{font-size:18px;fill:#a8b8d5}.label{font-size:20px;fill:#f3f7ff;font-weight:650}.title{font-size:34px;fill:#f3f7ff;font-weight:700}.sub{font-size:20px;fill:#a8b8d5}</style>',
    ]


def rect(x: float, y: float, w: float, h: float, fill: str = PANEL, stroke: str = LINE, r: int = 20) -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'


def txt(x: float, y: float, content: object, klass: str = "label", color: str | None = None, anchor: str = "start") -> str:
    extra = f' style="fill:{color}"' if color else ""
    return f'<text x="{x}" y="{y}" class="{klass}" text-anchor="{anchor}"{extra}>{esc(content)}</text>'


def line(x1: float, y1: float, x2: float, y2: float, color: str = LINE, width: int = 2, arrow: bool = False) -> str:
    marker = ' marker-end="url(#arrow)"' if arrow else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"{marker}/>'


def write(name: str, parts: list[str]) -> None:
    (ASSETS / name).write_text("\n".join(parts + ["</svg>"]) + "\n", encoding="utf-8")


def architecture() -> None:
    p = svg_start(1200, 570, "CoPE architecture: event, local patch, validation, ledger, planning and recovery")
    p += [txt(60, 68, "Task state, one verified change at a time", "title"),
          txt(60, 103, "An event updates only the commitments it touches.", "sub")]
    boxes = [
        (60, 170, 245, 126, "01  INPUT", "Request + evidence", "goal change · failure", CYAN),
        (355, 170, 245, 126, "02  PROPOSE", "Typed local patch", "insert · override · pause", PURPLE),
        (650, 170, 245, 126, "03  CHECK", "Atomic validator", "authority · history · proof", AMBER),
        (945, 170, 195, 126, "04  KEEP", "State ledger", "IDs · provenance", GREEN),
    ]
    for x, y, w, h, tag, heading, detail, accent in boxes:
        p += [rect(x, y, w, h), rect(x + 18, y + 17, 9, 9, accent, accent, 4),
              txt(x + 38, y + 29, tag, "small", accent), txt(x + 20, y + 71, heading),
              txt(x + 20, y + 103, detail, "small")]
    for x in (305, 600, 895):
        p.append(line(x + 7, 233, x + 43, 233, "#7386a7", 3, True))
    p += [line(1043, 296, 1043, 352, "#7386a7", 3, True),
          rect(650, 365, 490, 135), txt(675, 402, "NEXT ACTION", "small", CYAN),
          txt(675, 437, "Plan from current state"), txt(675, 471, "or route one failed attempt", "small"),
          rect(60, 365, 540, 135), txt(85, 402, "PERSISTENT TASK STATE", "small", GREEN),
          txt(85, 437, "Stable task IDs + event history"),
          txt(85, 471, "Unrelated work stays in the ledger", "small"),
          line(650, 432, 610, 432, "#7386a7", 3, True)]
    write("architecture.svg", p)


STEPS = [
    ("01", "Initial task", "Cup → shelf", "insert", CYAN),
    ("02", "Goal revision", "Cup → cabinet", "override", PURPLE),
    ("03", "Task insertion", "Close cabinet", "insert", AMBER),
    ("04", "Interruption", "Cup position uncertain", "suspend", RED),
    ("05", "Local check", "Cup seen again", "revalidate", CYAN),
    ("06", "Selective recovery", "Resume revised task", "restore", GREEN),
]


def timeline() -> None:
    p = svg_start(1200, 520, "Six steps in the deterministic task-state demo")
    p += [txt(60, 64, "A changed request does not erase the task history", "title"),
          txt(60, 100, "The runnable example applies six patches to one persistent ledger.", "sub")]
    for i, (num, title, detail, op, accent) in enumerate(STEPS):
        col, row = i % 3, i // 3
        x, y = 60 + col * 385, 150 + row * 171
        p += [rect(x, y, 355, 143), rect(x + 17, y + 19, 48, 30, accent, accent, 9),
              txt(x + 41, y + 41, num, "small", BG, "middle"),
              txt(x + 78, y + 44, title), txt(x + 20, y + 91, detail, "small"),
              txt(x + 20, y + 123, op.upper(), "small", accent)]
        if col < 2:
            p.append(line(x + 357, y + 72, x + 380, y + 72, "#7386a7", 2, True))
    p += [txt(60, 502, "The close-cabinet task stays in place while the cup task is checked and resumed.", "small")]
    write("task-state-timeline.svg", p)


def scaling() -> None:
    with (ROOT / "results" / "state_scaling.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_method = {m: {int(r["commitments"]): r for r in rows if r["method"] == m}
                 for m in {r["method"] for r in rows}}
    methods = [("cope_semantic", "CoPE", CYAN), ("neutral_typed", "Neutral typed", GREEN),
               ("compact_semantic", "Compact edit", PURPLE), ("fsr_semantic", "Full regeneration", AMBER)]
    p = svg_start(1200, 660, "State scaling correctness and aggregate completion tokens")
    p += [txt(60, 63, "State scaling: 36 cases at each size", "title"),
          txt(60, 99, "Correct final states and total output tokens from the released aggregate table.", "sub"),
          rect(60, 139, 530, 419), rect(610, 139, 530, 419),
          txt(84, 180, "Correct final states", "label"), txt(634, 180, "Aggregate output tokens", "label")]
    sizes = [4, 16, 32]
    for panel in (0, 1):
        x0 = 105 if panel == 0 else 655
        ytop, ybot = 223, 488
        for j in range(5):
            y = ybot - j * (ybot - ytop) / 4
            p += [line(x0, y, x0 + 445, y, LINE, 1),
                  txt(x0 - 12, y + 6, str(j * 9) if panel == 0 else f"{j * 50}k", "small", anchor="end")]
        for i, s in enumerate(sizes):
            x = x0 + 40 + i * 175
            p.append(txt(x, 523, str(s), "small", anchor="middle"))
        for method, label, color in methods:
            coords = []
            for i, s in enumerate(sizes):
                row = by_method[method][s]
                val = int(row["correct_after_order_insensitive_rescore"] if panel == 0 else row["completion_tokens"])
                ymax = 36 if panel == 0 else 200000
                coords.append((x0 + 40 + i * 175, ybot - val / ymax * (ybot - ytop)))
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            p.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
            for x, y in coords:
                p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{color}" stroke="{BG}" stroke-width="2"/>')
    for i, (_, label, color) in enumerate(methods):
        x = 80 + i * 265
        p += [line(x, 605, x + 27, 605, color, 5), txt(x + 37, 612, label, "small")]
    p += [txt(600, 645, "At 32: CoPE 6,891 vs full regeneration 191,787 tokens (96.4% less).", "small", anchor="middle")]
    write("state-scaling.svg", p)


def routing() -> None:
    with (ROOT / "results" / "routing_comparisons.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    p = svg_start(1200, 870, "All ten formal failure-routing comparisons and paired confidence intervals")
    p += [txt(60, 65, "Failure routing: all 10 comparisons", "title"),
          txt(60, 101, "Difference from each baseline in percentage points; bars show reported 95% intervals.", "sub"),
          rect(60, 144, 1080, 645)]
    x0, x1 = 390, 1045
    xmin, xmax = -12, 20
    def pos(v: float) -> float:
        return x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)
    for tick in [-10, -5, 0, 5, 10, 15, 20]:
        x = pos(tick)
        p += [line(x, 201, x, 738, "#57708d" if tick == 0 else LINE, 2 if tick == 0 else 1),
              txt(x, 766, f"{tick:+d}", "small", anchor="middle")]
    p += [txt(78, 191, "BASELINE", "small"), txt(390, 191, "CoPE minus baseline", "small"),
          txt(78, 229, "A  ·  failed attempt", "small", CYAN),
          txt(78, 510, "B  ·  module / no update", "small", PURPLE)]
    names = {"all_failure_episode": "All-failure episode", "flat_trace": "Flat trace",
             "generic_persistent": "Generic persistent", "skill_contract": "Skill contract",
             "terminal_skill": "Terminal skill"}
    for i, row in enumerate(rows):
        y = 270 + i * 50 + (23 if i >= 5 else 0)
        lo = float(row["ci_lower"]) * 100
        hi = float(row["ci_upper"]) * 100
        diff = float(row["difference"]) * 100
        color = CYAN if row["experiment"] == "Exp2A" else PURPLE
        if row["positive_signal"] != "True":
            color = MUTED
        p += [txt(80, y + 7, names[row["comparator"]], "small", TEXT if row["positive_signal"] == "True" else MUTED),
              line(pos(lo), y, pos(hi), y, color, 4),
              line(pos(lo), y - 7, pos(lo), y + 7, color, 3),
              line(pos(hi), y - 7, pos(hi), y + 7, color, 3),
              f'<circle cx="{pos(diff):.1f}" cy="{y}" r="7" fill="{color}"/>',
              txt(1061, y + 7, f"{diff:+.2f}", "small", color)]
    p += [txt(600, 835, "Colored rows are the four positive comparisons; gray rows include null and negative results.", "small", anchor="middle")]
    write("failure-routing.svg", p)


def video() -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
        import imageio_ffmpeg
    except ImportError:
        print("Skipping video: install optional visuals dependencies with python3 -m pip install '.[visuals]'")
        return

    def font(size: int, heavy: bool = False):
        names = ("Arial Bold.ttf", "DejaVuSans-Bold.ttf") if heavy else ("Arial.ttf", "DejaVuSans.ttf")
        for name in names:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default(size=size)

    W, H, fps, stage_frames = 1280, 720, 15, 36
    titles = ["Initial task", "Goal revision", "Task insertion", "Task suspension", "Local check", "Selective recovery"]
    subtitles = ["Place the cup on the shelf", "Change destination to the cabinet", "Add: close the cabinet afterward",
                 "Cup position is uncertain", "New observation: cup is visible", "Resume only the paused cup task"]
    operations = ["INSERT", "OVERRIDE", "INSERT", "SUSPEND", "REVALIDATE", "RESTORE"]
    status = [
        [("place-cup", "ACTIVE", CYAN)],
        [("place-cup", "OVERRIDDEN", MUTED), ("place-cup-revised", "ACTIVE", PURPLE)],
        [("place-cup", "OVERRIDDEN", MUTED), ("place-cup-revised", "ACTIVE", PURPLE), ("close-cabinet", "ACTIVE", AMBER)],
        [("place-cup", "OVERRIDDEN", MUTED), ("place-cup-revised", "SUSPENDED", RED), ("close-cabinet", "ACTIVE", AMBER)],
        [("place-cup", "OVERRIDDEN", MUTED), ("place-cup-revised", "SUSPENDED", CYAN), ("close-cabinet", "ACTIVE", AMBER)],
        [("place-cup", "OVERRIDDEN", MUTED), ("place-cup-revised", "ACTIVE", GREEN), ("close-cabinet", "ACTIVE", AMBER)],
    ]
    def frame(stage: int, progress: float):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((35, 35, 1245, 685), radius=32, fill=PANEL, outline=LINE, width=3)
        d.text((72, 67), "CoPE  /  TASK STATE", font=font(22, True), fill=CYAN)
        d.text((72, 113), titles[stage], font=font(51, True), fill=TEXT)
        d.text((75, 181), subtitles[stage], font=font(27), fill=MUTED)
        d.rounded_rectangle((72, 259, 755, 569), radius=24, fill="#0b1427", outline=LINE, width=2)
        d.text((104, 285), "PERSISTENT LEDGER", font=font(21, True), fill=CYAN)
        for j, (name, state, color) in enumerate(status[stage]):
            y = 334 + 74 * j
            d.rounded_rectangle((102, y, 725, y + 58), radius=14, fill="#17243c")
            d.ellipse((121, y + 19, 139, y + 37), fill=color)
            d.text((157, y + 14), name, font=font(25, True), fill=TEXT)
            sw = d.textbbox((0, 0), state, font=font(19, True))[2]
            d.text((703 - sw, y + 19), state, font=font(19, True), fill=color)
        d.rounded_rectangle((800, 259, 1208, 569), radius=24, fill="#0b1427", outline=LINE, width=2)
        d.text((835, 286), "PATCH  /  %02d" % (stage + 1), font=font(21, True), fill=PURPLE)
        d.text((835, 341), operations[stage], font=font(37, True), fill=TEXT)
        d.text((835, 412), "Only affected task IDs", font=font(22), fill=MUTED)
        d.text((835, 446), "change at this step.", font=font(22), fill=MUTED)
        for i in range(6):
            x = 72 + i * 191
            color = GREEN if i < stage else (CYAN if i == stage else LINE)
            d.rounded_rectangle((x, 609, x + 168, 618), radius=4, fill=color)
        x = 72 + stage * 191
        d.rounded_rectangle((x, 609, x + int(168 * progress), 618), radius=4, fill=CYAN)
        d.text((72, 639), "Symbolic walkthrough  ·  deterministic example  ·  no robot or model call", font=font(19), fill=MUTED)
        return im
    poster = frame(3, 0.65)
    poster.save(ASSETS / "video-poster.png", optimize=True)
    gif_frames = [frame(stage, (i + 1) / 8).resize((800, 450), Image.Resampling.LANCZOS)
                  for stage in range(6) for i in range(8)]
    gif_frames[0].save(ASSETS / "task-state-walkthrough.gif", save_all=True, append_images=gif_frames[1:],
                       duration=180, loop=0, optimize=True)
    writer = imageio_ffmpeg.write_frames(str(ASSETS / "task-state-walkthrough.mp4"), (W, H), fps=fps,
                                          codec="libx264", output_params=["-crf", "25"])
    writer.send(None)
    for stage in range(6):
        for f in range(stage_frames):
            writer.send(frame(stage, (f + 1) / stage_frames).tobytes())
    writer.close()
    print(f"Rendered {6 * stage_frames / fps:.1f}s symbolic video")


if __name__ == "__main__":
    architecture()
    timeline()
    scaling()
    routing()
    video()
    print("Visual assets:", ASSETS)
