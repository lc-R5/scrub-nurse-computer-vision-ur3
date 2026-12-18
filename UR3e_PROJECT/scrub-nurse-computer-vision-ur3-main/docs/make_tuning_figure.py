"""Generate docs/images/hsv_tuning_guide.png, the explanatory figure for the colour tuning panel.

Run from the repository root:  python docs/make_tuning_figure.py
"""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from colour_detector.color_markers import DEFAULT_RANGES, color_mask

OUT = Path("docs/images/hsv_tuning_guide.png")
COLORS = {"red": "#e0302a", "green": "#22a332", "blue": "#2a62e0"}


def hue_strip(ax, ranges):
    hues = np.arange(180, dtype=np.uint8)
    hsv = np.stack([hues, np.full(180, 255, np.uint8), np.full(180, 255, np.uint8)], -1)
    ax.imshow(cv2.cvtColor(hsv[None], cv2.COLOR_HSV2RGB), aspect="auto", extent=(0, 180, 0, 1))
    for i, (name, (lo, hi, _, _)) in enumerate(ranges.items()):
        y = 1.15 + i * 0.35
        spans = [(lo, hi)] if lo <= hi else [(lo, 180), (0, hi)]
        for a, b in spans:
            ax.add_patch(Rectangle((a, y), b - a, 0.22, color=COLORS[name], clip_on=False))
        ax.text(-3, y + 0.11, name, ha="right", va="center", color=COLORS[name], fontweight="bold")
        label = f"H min {lo} → H max {hi}" + ("  (wraps around 0)" if lo > hi else "")
        if lo <= hi:  # label inside the bar
            ax.text(lo + 1, y + 0.11, label, va="center", fontsize=8, color="white", fontweight="bold")
        else:  # wrapped red band: label next to the 0..H max part
            ax.text(hi + 2, y + 0.11, label, va="center", fontsize=8, color=COLORS[name],
                    fontweight="bold")
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 2.3)
    ax.set_yticks([])
    ax.set_xlabel("Hue (H), OpenCV scale 0–179")
    ax.set_title("A · H min / H max choose WHICH colour", loc="left", fontweight="bold")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def sv_plane(ax, s_min, v_min, hue=110):
    s, v = np.meshgrid(np.arange(256), np.arange(256))
    hsv = np.stack([np.full_like(s, hue), s, v], -1).astype(np.uint8)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(float)
    rejected = (s < s_min) | (v < v_min)
    rgb[rejected] = rgb[rejected] * 0.25 + 40  # dim rejected area
    ax.imshow(rgb.astype(np.uint8), origin="lower", extent=(0, 255, 0, 255))
    ax.axvline(s_min, color="white", lw=2, ls="--")
    ax.axhline(v_min, color="white", lw=2, ls="--")
    ax.text(s_min + 4, 245, f"S min = {s_min}", color="white", va="top", fontsize=9, fontweight="bold")
    ax.text(250, v_min + 5, f"V min = {v_min}", color="white", ha="right", fontsize=9, fontweight="bold")
    ax.text((s_min + 255) / 2, (v_min + 255) / 2, "ACCEPTED", color="white", ha="center",
            fontweight="bold", fontsize=12)
    ax.text(s_min / 2, 150, "too grey /\nwashed out\n(raise S min\nto reject)", color="white",
            ha="center", fontsize=8)
    ax.text(180, v_min / 2, "too dark (lower V min\nfor shadows)", color="white", ha="center",
            va="center", fontsize=8)
    ax.set_xlabel("Saturation (S): grey → vivid")
    ax.set_ylabel("Value (V): dark → bright")
    ax.set_title("B · S min / V min choose HOW vivid and bright\n(example: blue hue)",
                 loc="left", fontweight="bold")


def guide_table(ax):
    rows = [
        ("Sticker lost in shadow", "V min", "lower ↓"),
        ("Sticker lost under strong light", "S min", "lower ↓"),
        ("Table / paper / glare detected", "S min", "raise ↑"),
        ("Similar colour detected (skin as red)", "H min / H max", "narrow ↔"),
        ("Sticker only partly detected", "H min / H max", "widen ↔"),
    ]
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=("What you see in the Masks window", "Slider", "Move"),
                     cellLoc="left", colLoc="left", loc="center", colWidths=(0.6, 0.22, 0.18))
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.7)
    for (r, _), cell in table.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if r == 0:
            cell.set_facecolor("#333333")
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
    ax.set_title("C · Quick guide", loc="left", fontweight="bold")


def demo_scene():
    """Synthetic table: red sticker (normal), green (in shadow), blue (washed out by light),
    plus two distractors: a skin-coloured patch and a light wooden strip."""
    rng = np.random.default_rng(1)
    img = np.full((220, 420, 3), 165, np.uint8) + rng.integers(0, 12, (220, 420, 3), dtype=np.uint8)
    cv2.rectangle(img, (150, 0), (290, 220), (95, 95, 95), -1)  # shadow band
    cv2.circle(img, (75, 70), 22, (40, 30, 210), -1)  # red, normal light
    cv2.circle(img, (220, 70), 22, (25, 70, 20), -1)  # green, in shadow
    cv2.circle(img, (355, 70), 22, (235, 185, 150), -1)  # blue, washed out
    cv2.ellipse(img, (110, 170), (60, 28), 0, 0, 360, (130, 160, 215), -1)  # skin
    cv2.rectangle(img, (300, 150), (410, 190), (190, 205, 215), -1)  # light wood / glare
    return img


def masks_overlay(img, ranges):
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    view = np.zeros_like(img)
    bgr = {"red": (42, 48, 224), "green": (50, 163, 34), "blue": (224, 98, 42)}
    for name, rng in ranges.items():
        view[color_mask(hsv, *rng) > 0] = bgr[name]
    return cv2.cvtColor(view, cv2.COLOR_BGR2RGB)


def tradeoff(axes):
    img = demo_scene()
    settings = [
        ("Scene: red normal · green in shadow ·\nblue washed out · skin + wood distractors", None),
        ("Too narrow: loses shadow & bright pieces",
         {"red": [172, 6, 150, 120], "green": [45, 75, 150, 120], "blue": [100, 125, 150, 120]}),
        ("Well tuned: 3 stickers, no false detections",
         {"red": [170, 8, 140, 40], "green": [35, 90, 50, 30], "blue": [90, 135, 60, 35]}),
        ("Too wide: skin and wood detected as red",
         {"red": [150, 25, 25, 20], "green": [30, 95, 25, 20], "blue": [85, 140, 25, 20]}),
    ]
    for ax, (title, rng) in zip(axes, settings):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if rng is None else masks_overlay(img, rng))
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    pos = axes[0].get_position()
    axes[0].figure.text(pos.x0, pos.y1 + 0.055,
                        "D · The trade-off (Masks window for three slider settings)",
                        fontweight="bold", fontsize=11)


def main():
    fig = plt.figure(figsize=(13, 10.5), dpi=130)
    gs = fig.add_gridspec(3, 4, height_ratios=(1, 1.35, 0.95), hspace=0.55, wspace=0.12)
    hue_strip(fig.add_subplot(gs[0, :2]), DEFAULT_RANGES)
    guide_table(fig.add_subplot(gs[0, 2:]))
    sv_plane(fig.add_subplot(gs[1, :2]), s_min=70, v_min=35)
    ax = fig.add_subplot(gs[1, 2:])
    ax.axis("off")
    ax.text(0, 0.95, "How a pixel is classified", fontweight="bold", fontsize=11, va="top")
    ax.text(0, 0.8,
            "Each pixel is converted from BGR to HSV.\n"
            "It counts as a colour only if ALL hold:\n\n"
            "      H min  ≤  H  ≤  H max\n"
            "      S  ≥  S min\n"
            "      V  ≥  V min\n\n"
            "Passing pixels form the mask. The mask is\n"
            "cleaned (opening + closing), the largest blob\n"
            "is kept, and its centroid is the piece position.\n\n"
            "Keys:  w = save values   r = reset defaults\n"
            "          t = show/hide panel",
            va="top", fontsize=10, family="monospace")
    tradeoff([fig.add_subplot(gs[2, i]) for i in range(4)])
    fig.suptitle("Colour tuning panel: what the sliders do", fontsize=15, fontweight="bold", x=0.07,
                 ha="left")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
