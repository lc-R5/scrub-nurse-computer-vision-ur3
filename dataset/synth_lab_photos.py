"""Bootstrap YOLO dataset from the 4 tray photos of 17 Dec 2026 (no new captures needed).

Usage (from the repository root):
    python -m dataset.synth_lab_photos                    # 480 train + 60 val images
    python -m dataset.synth_lab_photos --train 200 --val 40 --out data/yolo_lab

Why: the tray layout changed (cross markers, hemostat added) and the trained E1-E3 models
have no 'hemostat' class. There was one lab session left and no time to capture and label
a new dataset, but there were 4 photos of the tray, each with ONE instrument removed:

    tray_missing_red   (no forceps)    tray_missing_green (no scissors)
    tray_missing_blue  (no hemostat)   tray_missing_white (no pliers)

So every instrument appears in 3 photos and every slot is empty in 1. That is enough to
recombine REAL pixels:
1. Segment: instrument X in photo P = |P - photo without X| inside X's area
   (exposure aligned first). "tool" mask = without its shadow (for the box), "full" mask =
   with shadow (for pasting). Boxes come from the tool mask.
2. Empty tray: per pixel, the photos in which no instrument covers it; the gaps between
   neighbouring disks (covered in every photo) are inpainted.
3. Slot mode (45 %): empty tray + a random subset of instruments in their own slots (+-35 px),
   from a random source photo, then a small camera move (+-6 deg, x0.85-1.15).
   Free mode (55 %): instruments cut out and pasted anywhere, any angle (0-360), x0.6-1.4,
   on a flipped / cropped tray or a plain surface - so the network learns the instrument
   shapes, not the slot positions.
4. Light: brightness x0.65-1.35, gamma, white balance +-15 %, saturation, noise, blur, JPEG.

Honest limits: 4 photos, one camera pose, one physical copy of each instrument. The 4
single-instrument photos (another background, other scale and angle) are NOT used: they are
the held-out test of whether the model generalises. Retrain on real captures when possible
(docs/vision_presence.md, "Retrain in the lab").
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from dataset.autolabel import CLASSES  # ["pliers", "scissors", "forceps", "hemostat"]

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT / "tests" / "data" / "lab_2026-12-17"
MISSING = {"forceps": "tray_missing_red.jpg", "scissors": "tray_missing_green.jpg",
           "hemostat": "tray_missing_blue.jpg", "pliers": "tray_missing_white.jpg"}
# Area of each slot in the 1280x951 photos (generous; the masks inside decide).
SLOT = {"forceps": (120, 110, 350, 780), "scissors": (320, 25, 715, 615),
        "hemostat": (690, 100, 950, 490), "pliers": (925, 60, 1220, 630)}
REF = "tray_missing_white.jpg"
OUT_SIZE = (640, 476)  # half resolution, as the training uses 416 px anyway


def soft(mask, dil=15, sigma=5.0):
    m = cv2.dilate(mask, np.ones((dil, dil), np.uint8)) if dil else mask
    return cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), sigma)[..., None]


def biggest(mask, frac):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros_like(mask)
    if n > 1:
        top = st[1:, cv2.CC_STAT_AREA].max()
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] >= frac * top:
                keep[lab == i] = 255
    return keep


class Scene:
    def __init__(self, photos: Path = PHOTOS):
        labels = json.loads((photos / "labels.json").read_text())["images"]
        self.tray = [f for f in labels if f.startswith("tray")]
        self.present = {f: labels[f]["present"] for f in self.tray}
        img = {f: cv2.imread(str(photos / f)).astype(np.float32) for f in self.tray}
        ref = np.ones(img[REF].shape[:2], bool)
        for x0, y0, x1, y1 in SLOT.values():
            ref[y0:y1, x0:x1] = False
        for f in self.tray:  # align every photo's exposure to the reference photo
            img[f] = np.clip(img[f] * (img[REF][ref].mean(0) / img[f][ref].mean(0)), 0, 255)
        self.img = img
        self.full, self.tool, self.box = {}, {}, {}
        k5 = np.ones((5, 5), np.uint8)
        for f in self.tray:
            for name in self.present[f]:
                p, q = img[f], img[MISSING[name]]
                diff = np.abs(cv2.GaussianBlur(p, (5, 5), 0) - cv2.GaussianBlur(q, (5, 5), 0)).max(2)
                roi = np.zeros(diff.shape, np.uint8)
                x0, y0, x1, y1 = SLOT[name]
                roi[y0:y1, x0:x1] = 255
                full = ((diff > 22).astype(np.uint8) * 255) & roi
                hp = cv2.cvtColor(p.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.int16)
                hq = cv2.cvtColor(q.astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.int16)
                dh = np.abs(hp[..., 0] - hq[..., 0])
                shadow = (hp[..., 2] < hq[..., 2] * 0.88) & (np.abs(hp[..., 1] - hq[..., 1]) < 30) & \
                         (np.minimum(dh, 180 - dh) < 12)
                tool = full.copy()
                tool[shadow] = 0
                close9 = np.ones((9, 9), np.uint8)
                full = biggest(cv2.morphologyEx(cv2.morphologyEx(full, cv2.MORPH_OPEN, k5), cv2.MORPH_CLOSE, close9), 0.02)
                tool = biggest(cv2.morphologyEx(cv2.morphologyEx(tool, cv2.MORPH_OPEN, k5), cv2.MORPH_CLOSE, close9), 0.05)
                ys, xs = np.nonzero(tool)
                self.full[(f, name)], self.tool[(f, name)] = full, tool
                self.box[(f, name)] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        self.empty = self._empty_tray()
        self.cutouts = self._cutouts()

    def _empty_tray(self):
        shape = self.img[REF].shape
        num, den = np.zeros(shape, np.float32), np.zeros(shape[:2] + (1,), np.float32)
        covered_everywhere = np.ones(shape[:2], bool)
        for f in self.tray:
            occ = np.zeros(shape[:2], np.uint8)
            for name in self.present[f]:
                x0, y0, x1, y1 = self.box[(f, name)]
                occ[max(0, y0 - 12):y1 + 12, max(0, x0 - 12):x1 + 12] = 255
                occ |= cv2.dilate(self.full[(f, name)], np.ones((31, 31), np.uint8))
            covered_everywhere &= occ > 0
            w = (1 - soft(occ, 0, 3.0)) ** 6 + 1e-6
            num += self.img[f] * w
            den += w
        hole = cv2.dilate(covered_everywhere.astype(np.uint8) * 255, np.ones((9, 9), np.uint8))
        return cv2.inpaint(np.clip(num / den, 0, 255).astype(np.uint8), hole, 15,
                           cv2.INPAINT_TELEA).astype(np.float32)

    def _cutouts(self):
        cut = {}
        for (f, name), full in self.full.items():
            x0, y0, x1, y1 = self.box[(f, name)]
            X0, Y0 = max(0, x0 - 30), max(0, y0 - 30)
            X1, Y1 = min(full.shape[1], x1 + 30), min(full.shape[0], y1 + 30)
            alpha = cv2.GaussianBlur(cv2.dilate(full, np.ones((7, 7), np.uint8))[Y0:Y1, X0:X1].astype(np.float32)
                                     / 255, (0, 0), 3)
            cut.setdefault(name, []).append((self.img[f][Y0:Y1, X0:X1].copy(), alpha,
                                             self.tool[(f, name)][Y0:Y1, X0:X1].copy()))
        return cut

    # ---- generation -------------------------------------------------------------------
    def slot_image(self, rng):
        out, boxes = self.empty.copy(), []
        names = [n for n in CLASSES if rng.random() < 0.62]
        rng.shuffle(names)
        for n in names:
            srcs = [f for f in self.tray if n in self.present[f]]
            f = srcs[rng.integers(len(srcs))]
            dx, dy = (int(rng.integers(-35, 36)), int(rng.integers(-30, 31))) if rng.random() < 0.7 else (0, 0)
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            size = (out.shape[1], out.shape[0])
            src = cv2.warpAffine(self.img[f], M, size, borderMode=cv2.BORDER_REFLECT)
            a = soft(cv2.warpAffine(self.full[(f, n)], M, size), 15, 13 / 3)
            out = out * (1 - a) + src * a
            x0, y0, x1, y1 = self.box[(f, n)]
            boxes.append([n, x0 + dx, y0 + dy, x1 + dx, y1 + dy])
        out = np.clip(out, 0, 255).astype(np.uint8)
        h, w = out.shape[:2]
        ang = rng.uniform(-6, 6)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, rng.uniform(0.85, 1.15))
        M[:, 2] += (rng.uniform(-0.06, 0.06) * w, rng.uniform(-0.06, 0.06) * h)
        out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        moved = []
        shrink = 1 - 0.35 * abs(np.sin(np.radians(ang)))  # a rotated box is looser than the object
        for n, x0, y0, x1, y1 in boxes:
            pts = np.array([[x0, y0, 1], [x1, y0, 1], [x0, y1, 1], [x1, y1, 1]], np.float32) @ M.T
            cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
            bw, bh = (pts[:, 0].max() - pts[:, 0].min()) * shrink, (pts[:, 1].max() - pts[:, 1].min()) * shrink
            xa, ya, xb, yb = max(0, cx - bw / 2), max(0, cy - bh / 2), min(w - 1, cx + bw / 2), min(h - 1, cy + bh / 2)
            if xb - xa > 20 and yb - ya > 20:
                moved.append([n, xa, ya, xb, yb])
        return out, moved

    def free_image(self, rng):
        out = self.empty.copy()
        if rng.random() < 0.5:
            out = out[:, ::-1]
        if rng.random() < 0.5:
            out = out[::-1]
        H, W = out.shape[:2]
        s = rng.uniform(0.6, 1.0)
        ch, cw = int(H * s), int(W * s)
        y, x = rng.integers(0, H - ch + 1), rng.integers(0, W - cw + 1)
        out = cv2.resize(np.ascontiguousarray(out[y:y + ch, x:x + cw]), (W, H)).astype(np.float32)
        if rng.random() < 0.3:  # plain cardboard-like or grey surface
            base = np.array(rng.choice([[150, 175, 200], [170, 170, 165], [120, 140, 160], [200, 200, 195]]), np.float32)
            out = np.clip(base + rng.normal(0, 6, out.shape), 0, 255).astype(np.float32)
        occupied, boxes = np.zeros((H, W), np.uint8), []
        for n in [n for n in CLASSES if rng.random() < 0.65]:
            patch, alpha, tool = self.cutouts[n][rng.integers(len(self.cutouts[n]))]
            h, w = patch.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), rng.uniform(0.6, 1.4))
            cos, sin = abs(M[0, 0]), abs(M[0, 1])
            nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
            M[0, 2] += nw / 2 - w / 2
            M[1, 2] += nh / 2 - h / 2
            if nw >= W or nh >= H:
                continue
            P = cv2.warpAffine(patch, M, (nw, nh))
            A = cv2.warpAffine(alpha, M, (nw, nh))[..., None]
            Tm = cv2.warpAffine(tool, M, (nw, nh), flags=cv2.INTER_NEAREST) > 0
            for _ in range(15):  # a place where it does not cover another instrument
                x, y = int(rng.integers(0, W - nw)), int(rng.integers(0, H - nh))
                if (occupied[y:y + nh, x:x + nw][Tm] > 0).mean() < 0.05:
                    break
            else:
                continue
            out[y:y + nh, x:x + nw] = out[y:y + nh, x:x + nw] * (1 - A) + P * A
            occupied[y:y + nh, x:x + nw][Tm] = 255
            ys, xs = np.nonzero(Tm)
            if len(xs) >= 50:
                boxes.append([n, x + xs.min(), y + ys.min(), x + xs.max(), y + ys.max()])
        return np.clip(out, 0, 255).astype(np.uint8), boxes

    @staticmethod
    def light(img, rng):
        o = img.astype(np.float32) * rng.uniform(0.65, 1.35)
        o[..., 2] *= rng.uniform(0.85, 1.15)
        o[..., 0] *= rng.uniform(0.85, 1.15)
        o = np.clip(o, 0, 255).astype(np.uint8)
        o = cv2.LUT(o, np.clip(((np.arange(256) / 255.0) ** rng.uniform(0.75, 1.35)) * 255, 0, 255).astype(np.uint8))
        hsv = cv2.cvtColor(o, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= rng.uniform(0.7, 1.2)
        o = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        sigma = rng.uniform(0, 8)
        if sigma > 1:
            o = np.clip(o.astype(np.int16) + rng.normal(0, sigma, o.shape).astype(np.int16), 0, 255).astype(np.uint8)
        k = int(rng.choice([1, 1, 3, 5]))
        if k > 1:
            o = cv2.GaussianBlur(o, (k, k), 0)
        return o

    def sample(self, rng):
        img, boxes = self.slot_image(rng) if rng.random() < 0.45 else self.free_image(rng)
        img = self.light(img, rng)
        sx, sy = OUT_SIZE[0] / img.shape[1], OUT_SIZE[1] / img.shape[0]
        img = cv2.resize(img, OUT_SIZE, interpolation=cv2.INTER_AREA)
        img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 96))])[1], 1)
        return img, [[n, a * sx, b * sy, c * sx, d * sy] for n, a, b, c, d in boxes]


def write_split(scene, out: Path, split: str, n: int, seed: int):
    rng = np.random.default_rng(seed)
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img, boxes = scene.sample(rng)
        h, w = img.shape[:2]
        stem = f"{split}_{i:04d}"
        cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), img)
        (out / "labels" / split / f"{stem}.txt").write_text("".join(
            f"{CLASSES.index(nm)} {(a + c) / 2 / w:.6f} {(b + d) / 2 / h:.6f} {(c - a) / w:.6f} {(d - b) / h:.6f}\n"
            for nm, a, b, c, d in boxes))


def write_real_tests(scene, photos: Path, out: Path):
    """The 8 photos as two test splits: test_tray (seen scene) and test_single (unseen)."""
    single_boxes = {  # instrument boxes in the single photos, from GrabCut + visual check
        "single_forceps_red.jpg": ("forceps", (540, 3, 742, 700)),
        "single_scissors_green.jpg": ("scissors", (527, 80, 930, 664)),
        "single_hemostat_blue.jpg": ("hemostat", (568, 205, 800, 646)),
        "single_pliers_white.jpg": ("pliers", (533, 135, 878, 811)),
    }
    labels = json.loads((photos / "labels.json").read_text())["images"]
    for f in labels:
        split = "test_tray" if f.startswith("tray") else "test_single"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(photos / f, out / "images" / split / f)
        h, w = cv2.imread(str(photos / f)).shape[:2]
        rows = [(n, *scene.box[(f, n)]) for n in labels[f]["present"]] if split == "test_tray" \
            else [(single_boxes[f][0], *single_boxes[f][1])]
        (out / "labels" / split / (Path(f).stem + ".txt")).write_text("".join(
            f"{CLASSES.index(n)} {(a + c) / 2 / w:.6f} {(b + d) / 2 / h:.6f} {(c - a) / w:.6f} {(d - b) / h:.6f}\n"
            for n, a, b, c, d in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, default=PHOTOS)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "yolo_lab")
    parser.add_argument("--train", type=int, default=480)
    parser.add_argument("--val", type=int, default=60)
    parser.add_argument("--preview", action="store_true", help="also write preview.jpg (12 labelled samples)")
    args = parser.parse_args()
    scene = Scene(args.photos)
    if args.out.exists():
        shutil.rmtree(args.out)
    write_split(scene, args.out, "train", args.train, 11)
    write_split(scene, args.out, "val", args.val, 12)
    write_real_tests(scene, args.photos, args.out)
    cv2.imwrite(str(args.out / "empty_tray.jpg"), scene.empty.astype(np.uint8))
    root = args.out.resolve()
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    for name, test in (("lab.yaml", "test_single"), ("lab_tray.yaml", "test_tray")):
        (args.out / name).write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/{test}\n"
                                     f"names:\n{names}\n")
    if args.preview:
        bgr = [(200, 200, 200), (0, 200, 0), (0, 0, 255), (255, 80, 0)]
        tiles = []
        for p in sorted((args.out / "images" / "train").glob("*.jpg"))[:12]:
            im = cv2.imread(str(p))
            h, w = im.shape[:2]
            for line in (args.out / "labels" / "train" / (p.stem + ".txt")).read_text().split("\n"):
                if line:
                    c, x, y, bw, bh = map(float, line.split())
                    cv2.rectangle(im, (int((x - bw / 2) * w), int((y - bh / 2) * h)),
                                  (int((x + bw / 2) * w), int((y + bh / 2) * h)), bgr[int(c)], 2)
            tiles.append(cv2.resize(im, (320, 238)))
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles) - len(tiles) % 4, 4)]
        if rows:
            cv2.imwrite(str(args.out / "preview.jpg"), np.vstack(rows))
    print(f"Written {args.out}: {args.train} train + {args.val} val synthetic images, 8 real test photos")


if __name__ == "__main__":
    main()
