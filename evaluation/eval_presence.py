"""Evaluate the presence checks on labelled photos, also under simulated lighting changes.

Usage (from the repository root):
    python -m evaluation.eval_presence                                   # colour + legacy
    python -m evaluation.eval_presence --methods colour,yolo,fusion
    python -m evaluation.eval_presence --folder tests/data/lab_2026-12-17 --random 10

A decision is correct when "confirmed" equals the truth (labels.json). Errors are split
into false PRESENT (dangerous: the robot would go to an empty slot) and false ABSENT
(annoying: the request is refused and repeated).

Perturbations simulate what changes between lab sessions: exposure (brightness, gamma),
white balance (warm/cool light), washed-out colour, sensor noise, defocus, the default
640x480 capture resolution, strong JPEG compression, and random combinations of all.

"legacy" is the colour code of the ZIP before this change (largest blob per colour, no
shape test, ranges from its config/hsv_ranges.json, stickers blue=pliers, white=hemostat):
it shows what would have happened in the lab with the stickers as they are now.
Writes results/presence_eval/summary.json and summary.md.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from presence import colour as C
from presence import tools as T

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "presence_eval"
LEGACY_RANGES = {"red": [165, 12, 80, 40, 255], "green": [40, 85, 120, 20, 255],
                 "blue": [90, 135, 70, 35, 255], "white": [0, 179, 0, 170, 60]}
LEGACY_STICKERS = {"pliers": "blue", "scissors": "green", "forceps": "red", "hemostat": "white"}


def wb(img, r, b):
    out = img.astype(np.float32)
    out[..., 2] *= r
    out[..., 0] *= b
    return np.clip(out, 0, 255).astype(np.uint8)


def gamma(img, g):
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def saturation(img, f):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * f, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def noise(img, sigma, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.int16) + rng.normal(0, sigma, img.shape).astype(np.int16), 0, 255).astype(np.uint8)


def jpeg(img, q):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


PERTURBATIONS = {
    "original": lambda im: im,
    "darker x0.6": lambda im: cv2.convertScaleAbs(im, alpha=0.6),
    "darker x0.8": lambda im: cv2.convertScaleAbs(im, alpha=0.8),
    "brighter x1.25": lambda im: cv2.convertScaleAbs(im, alpha=1.25),
    "gamma 0.7": lambda im: gamma(im, 0.7),
    "gamma 1.5": lambda im: gamma(im, 1.5),
    "warm light": lambda im: wb(im, 1.15, 0.85),
    "cool light": lambda im: wb(im, 0.85, 1.15),
    "very warm light": lambda im: wb(im, 1.3, 0.75),
    "washed out (S x0.7)": lambda im: saturation(im, 0.7),
    "noise sigma 10": lambda im: noise(im, 10),
    "defocus blur 7": lambda im: cv2.GaussianBlur(im, (7, 7), 0),
    "640x480": lambda im: cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA),
    "jpeg q30": lambda im: jpeg(im, 30),
}


def random_perturbation(im, seed):
    rng = np.random.default_rng(seed)
    im = cv2.convertScaleAbs(im, alpha=rng.uniform(0.7, 1.3))
    im = gamma(im, rng.uniform(0.8, 1.25))
    im = wb(im, rng.uniform(0.88, 1.12), rng.uniform(0.88, 1.12))
    im = noise(im, rng.uniform(0, 8), seed)
    k = int(rng.choice([1, 3, 5]))
    if k > 1:
        im = cv2.GaussianBlur(im, (k, k), 0)
    s = rng.uniform(0.5, 1.0)
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def legacy_checker(tools):
    """The ZIP's colour rule: largest blob >= 150 px of the sticker colour = present."""
    def check(frame):
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        out = {}
        for t in tools:
            mask = C.colour_mask(hsv, *LEGACY_RANGES[LEGACY_STICKERS[t.name]])
            cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            out[t.name] = any(cv2.contourArea(c) >= 150 for c in cs)
        return out
    return check


def build_checkers(methods, tools, weights):
    checkers = {}
    ranges = C.load_ranges()
    if "legacy" in methods:
        checkers["legacy"] = legacy_checker(tools)
    if "colour" in methods:
        from presence.check_opencv import make_checker
        ck = make_checker(tools, ranges)
        checkers["colour"] = lambda f: {n: s.confirmed for n, s in ck(f)[0].items()}
    if "yolo" in methods or "fusion" in methods:
        from presence import yolo as Y
        det = Y.YoloPresence(weights)
        if "yolo" in methods:
            from presence.check_yolo import make_checker as mk_y
            cy = mk_y(tools, det)
            checkers["yolo"] = lambda f: {n: s.confirmed for n, s in cy(f)[0].items()}
        if "fusion" in methods:
            from presence.check_fusion import make_checker as mk_f
            cf = mk_f(tools, ranges, det)
            checkers["fusion"] = lambda f: {n: s.confirmed for n, s in cf(f)[0].items()}
    return checkers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=ROOT / "tests" / "data" / "lab_2026-12-17")
    parser.add_argument("--methods", default="legacy,colour")
    parser.add_argument("--weights", type=Path, default=ROOT / "runs" / "yolo" / "LAB4" / "weights" / "best.onnx")
    parser.add_argument("--random", type=int, default=10, help="random combined perturbations per image")
    parser.add_argument("--tools", help="default: the robot tools + pliers")
    args = parser.parse_args()

    labels = json.loads((args.folder / "labels.json").read_text())["images"]
    tools = T.select(args.tools, include_extra=True)
    methods = [m.strip() for m in args.methods.split(",")]
    checkers = build_checkers(methods, tools, args.weights)
    images = {name: cv2.imread(str(args.folder / name)) for name in labels}

    cases = [(p, fn) for p, fn in PERTURBATIONS.items()]
    cases += [(f"random #{i}", (lambda i: lambda im, name: random_perturbation(im, hash((name, i)) % 2**32))(i))
              for i in range(args.random)]
    stats = {m: {} for m in checkers}
    times = {m: [] for m in checkers}
    errors_detail = {m: [] for m in checkers}
    for pname, fn in cases:
        group = "random" if pname.startswith("random") else pname
        for name, img in images.items():
            frame = fn(img, name) if pname.startswith("random") else fn(img)
            truth = labels[name]["present"]
            for m, ck in checkers.items():
                t0 = time.perf_counter()
                said = ck(frame)
                times[m].append((time.perf_counter() - t0) * 1000)
                s = stats[m].setdefault(group, {"n": 0, "false_present": 0, "false_absent": 0})
                for t in tools:
                    exp = t.name in truth
                    s["n"] += 1
                    if said[t.name] and not exp:
                        s["false_present"] += 1
                        errors_detail[m].append(f"{pname} / {name}: {t.name} said PRESENT")
                    elif not said[t.name] and exp:
                        s["false_absent"] += 1
                        errors_detail[m].append(f"{pname} / {name}: {t.name} said ABSENT")

    OUT.mkdir(parents=True, exist_ok=True)
    groups = list(PERTURBATIONS) + (["random"] if args.random else [])
    lines = ["| condition | " + " | ".join(f"{m} acc. | {m} false P / false A" for m in checkers) + " |",
             "|---|" + "---|---|" * len(checkers)]
    for g in groups:
        row = [g]
        for m in checkers:
            s = stats[m][g]
            acc = 1 - (s["false_present"] + s["false_absent"]) / s["n"]
            row += [f"{acc:.3f}", f"{s['false_present']} / {s['false_absent']}"]
        lines.append("| " + " | ".join(row) + " |")
    total = ["**all**"]
    for m in checkers:
        n = sum(s["n"] for s in stats[m].values())
        fp = sum(s["false_present"] for s in stats[m].values())
        fa = sum(s["false_absent"] for s in stats[m].values())
        total += [f"**{1 - (fp + fa) / n:.3f}**", f"**{fp} / {fa}** (of {n})"]
    lines.append("| " + " | ".join(total) + " |")
    lines.append("")
    lines.append("Mean time per frame: " + ", ".join(f"{m} {np.mean(times[m]):.0f} ms" for m in checkers))
    md = "\n".join(lines)
    print(md)
    (OUT / "summary.md").write_text(md + "\n")
    (OUT / "summary.json").write_text(json.dumps({"stats": stats, "errors": errors_detail,
                                                  "ms_per_frame": {m: float(np.mean(v)) for m, v in times.items()}},
                                                 indent=2))
    for m, errs in errors_detail.items():
        if errs:
            print(f"\n{m}: first errors")
            for e in errs[:12]:
                print("  ", e)


if __name__ == "__main__":
    main()
