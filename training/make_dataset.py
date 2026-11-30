"""Build the YOLO dataset from the captured sessions, split BY SESSION.

Usage:
    python -m training.make_dataset                       # default split (see below)
    python -m training.make_dataset --val s04 --test s05  # choose sessions explicitly

Default split: sessions recorded without stickers -> "nosticker" test set; of the rest,
the last session -> test, the one before -> val, all others -> train.

Why by session: consecutive frames of one session are near-copies. A random frame split
would put near-copies in train and test, and the test score would be inflated.

Output: data/yolo/images|labels/<split>/<session>_<NNNN>.*, data/yolo/instruments.yaml,
data/yolo/instruments_nosticker.yaml and data/yolo/stats.json.
With fewer than 3 sticker sessions it falls back to a BLOCK split inside each session: the
first 70% of frames (in capture order) -> train, next 15% -> val, last 15% -> test. Blocks
of consecutive frames leak less than a random split, but less independent than sessions.
Images that still have unknown boxes are skipped (name them in training.review first).
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2

from training.autolabel import CLASSES, read_annotation
from training.capture import RAW_DIR

OUT = Path("data/yolo")


def session_has_stickers(session: Path) -> bool:
    meta = session / "session.json"
    return json.loads(meta.read_text()).get("stickers", True) if meta.exists() else True


def default_split(sessions: list[Path], val: str | None, test: str | None) -> dict[str, str]:
    with_st = [s.name for s in sessions if session_has_stickers(s)]
    split = {s.name: "nosticker" for s in sessions if not session_has_stickers(s)}
    if len(with_st) < 3 and not (val and test):
        print(f"Only {len(with_st)} sticker session(s): using a 70/15/15 block split in each one")
        split.update({s: "blocks" for s in with_st})
        return split
    test = test or with_st[-1]
    val = val or [s for s in with_st if s != test][-1]
    for s in with_st:
        split[s] = "test" if s == test else "val" if s == val else "train"
    return split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val")
    parser.add_argument("--test")
    args = parser.parse_args()

    sessions = sorted(p for p in RAW_DIR.iterdir() if p.is_dir())
    split = default_split(sessions, args.val, args.test)
    if OUT.exists():
        shutil.rmtree(OUT)

    stats = {k: {"images": 0, "boxes": Counter(), "skipped": 0, "sessions": []}
             for k in ("train", "val", "test", "nosticker")}
    for session in sessions:
        images = sorted(session.glob("[0-9]*.png"))
        for idx, img_path in enumerate(images):
            part = split[session.name]
            if part == "blocks":
                frac = idx / max(len(images), 1)
                part = "train" if frac < 0.70 else "val" if frac < 0.85 else "test"
            if session.name not in stats[part]["sessions"]:
                stats[part]["sessions"].append(session.name)
            (OUT / "images" / part).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / part).mkdir(parents=True, exist_ok=True)
            ann = read_annotation(img_path.with_suffix(".json"))
            if any(b[0] < 0 for b in ann["boxes"]):
                stats[part]["skipped"] += 1
                continue
            h, w = cv2.imread(str(img_path)).shape[:2]
            name = f"{session.name}_{img_path.stem}"
            shutil.copy(img_path, OUT / "images" / part / f"{name}.png")
            lines = [f"{c} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"
                     for c, x, y, bw, bh in ann["boxes"]]
            (OUT / "labels" / part / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            stats[part]["images"] += 1
            stats[part]["boxes"].update(CLASSES[b[0]] for b in ann["boxes"])

    root = OUT.resolve()
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (OUT / "instruments.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    stats = {k: v for k, v in stats.items() if v["sessions"]}
    if "nosticker" in stats:
        (OUT / "instruments_nosticker.yaml").write_text(
            f"path: {root}\ntrain: images/train\nval: images/nosticker\ntest: images/nosticker\nnames:\n{names}\n")

    print(f"{'split':10s} {'sessions':16s} {'images':>6s} " + " ".join(f"{c:>9s}" for c in CLASSES) + "  skipped")
    for part in ("train", "val", "test", "nosticker"):
        if part in stats:
            s = stats[part]
            print(f"{part:10s} {','.join(s['sessions']):16s} {s['images']:6d} "
                  + " ".join(f"{s['boxes'][c]:9d}" for c in CLASSES) + f"  {s['skipped']}")
    (OUT / "stats.json").write_text(json.dumps(
        {k: {**v, "boxes": dict(v["boxes"])} for k, v in stats.items()}, indent=2))


if __name__ == "__main__":
    main()
