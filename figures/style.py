"""Shared style and drawing helpers for figures/merging.py (Opus 5.5, Experiments 9-11) and figures/theta.py (Theta,
Experiments 12-14).

Colours (colour-blind safe). Tasks: neon blue = parent A's (circles; Breakout), strong red = parent B's (squares;
Asterix), grey = invalid sample. Network size of a merge: lavender = 1x (fixed size, the parents' shape), sand =
1.25-1.75x (width budget, Exp. 11/14), mint = 2x (free shape: room for both parents side by side); sizes appear as
light tints (chips, background bands) and are always labelled as well. Checked by simulating protanopia,
deuteranopia and tritanopia (Machado et al. 2009) and measuring OKLab distances x 100: blue-red >= 29 under every
simulation; every pair involving the invalid grey >= 18; the bars on the tinted bands >= 28 (grey bars >= 11). Blue
and red have the same lightness, so they do not separate in a greyscale print.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E9, E10, E11, E12, E13, E14 = (os.path.join(ROOT, d) for d in (
    "exp9_merge_diffusion", "exp10_merge_minatar", "exp11_merge_diffusion_budget", "exp12_theta_merge_diffusion",
    "exp13_theta_merge_minatar", "exp14_theta_merge_diffusion_budget"))

A_COL, B_COL, INVALID = "#1e90ff", "#ff1f3d", "#c4c4c4"
INK, MUTED, SURFACE, SWITCH = "#191919", "#666666", "#ffffff", "#2b2b2b"
SIZES = {"1x": ("#9467bd", "fixed size"), "budget": ("#ddcc77", "width budget"), "2x": ("#44bb99", "free shape")}
STYLE_FC = "#efefef"   # legend swatches for bar styles (plain vs hatched), not a category colour
# Ways to merge (figures/barrier.py, figures/data_needed.py): the colours of the thesis' Figure 3.5 (loss barrier of
# weight matching), read from main.pdf. Orange = weight matching as published, as there; grey dashed = plain averaging,
# as there. cvd_check.py: every pair >= 18.9 under normal vision, >= 10.2 under simulated protanopia, deuteranopia
# and tritanopia (OKLab x 100); every method also has its own marker and line style.
M_MATCH, M_LEARNED, M_THETA, M_AVERAGE, M_SCRATCH = "#f47230", "#257de0", "#00b894", "#666666", "#c9c9c9"
BAND, BAND_DARK = "#ececec", "#d4d4d4"   # "at the parents' level" (as the grey band of Figure 3.3); "not reached"
CHECK = r"$\checkmark$"
LABEL_COLOR = {0: A_COL, 1: B_COL, 2: INVALID, 3: INVALID}   # classifier labels: circle, square, triangle, invalid
DASH = (0, (2, 2))


def tint(color, a=0.18):
    c = np.array(matplotlib.colors.to_rgb(color))
    return tuple(1 - a * (1 - c))


def load(path):
    return json.load(open(path))


def ok(rec):   # all success criteria met (the pruning baseline is scored on S1 and S2 only)
    v = rec.get("verdict")
    return v["outcome"] == "success" if v else bool(rec["S1_generation"] and rec["S2_variety"])


def setup():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                         "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "hatch.color": SURFACE, "hatch.linewidth": 0.7,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                         "pdf.fonttype": 42})


def title(ax, letter, text, pad=4):
    ax.set_title(f"{letter})  {text}", loc="left", fontsize=8.5, color=INK, pad=pad)


def save(fig, name):
    out = os.path.join(ROOT, "figures", name)
    for ext in (".pdf", ".png"):
        fig.savefig(out + ext, bbox_inches="tight", pad_inches=0.03)
    print("wrote", out + ".pdf", out + ".png")


# ---------------------------------------------------------------- the size key
def size_key(ax, mode):
    """What 1x, 1.25-1.75x and 2x mean, drawn to scale in hidden units (diffusion parents: 64 units per layer).
    mode 'opus': the merged network's units are Opus' to assign; 'theta': where A and B are padded before encoding."""
    ax.set_xlim(-2, 500)
    ax.set_ylim(-1.0, 2.0)
    ax.set_axis_off()

    def box(x0, w, y0, h, fc, ec="none", lw=0.8):
        ax.add_patch(Rectangle((x0, y0), w, h, facecolor=fc, edgecolor=ec, lw=lw))

    def units(x, y, s, color=SURFACE):
        ax.text(x, y, s, ha="center", va="center", fontsize=6, color=color)

    def header(xc, s):
        ax.text(xc, 1.12, s, ha="center", va="bottom", fontsize=7, color=INK)

    def caption(xc, s):
        ax.text(xc, -0.12, s, ha="center", va="top", fontsize=6, color=MUTED, linespacing=1.2)

    def parents_rows(x_a, x_b, w=64):
        box(x_a, w, 0.53, 0.38, A_COL)
        box(x_b, w, 0.09, 0.38, B_COL)
        units(x_a + w / 2, 0.72, "A")
        units(x_b + w / 2, 0.28, "B")

    ax.text(-2, 1.95, "Size of the merged network: hidden units per layer, drawn to scale (diffusion models; the "
            "MinAtar networks have half as many)", ha="left", va="top", fontsize=7, color=INK)
    # parents
    header(32, "Parents")
    parents_rows(0, 0)
    caption(32, "64 units each,\none task each")
    # 1x
    c, name = SIZES["1x"]
    x0 = 108
    header(x0 + 32, f"1×: {name}")
    box(x0, 64, 0, 1, tint(c), c)
    if mode == "opus":
        units(x0 + 32, 0.5, "64", INK)
        caption(x0 + 32, "the parents' shape:\nboth tasks share 64 units")
    else:
        parents_rows(x0, x0)
        caption(x0 + 32, "A and B padded into\nthe same 64 units")
    # width budget
    c, name = SIZES["budget"]
    x0 = 216
    header(x0 + 56, f"1.25–1.75×: {name}")
    if mode == "opus":
        for k, w in enumerate((80, 96, 112)):
            box(x0, w, 0.68 - 0.34 * k, 0.3, tint(c), c)
            units(x0 + w / 2, 0.83 - 0.34 * k, str(w), INK)
        caption(x0 + 56, "too small to hold\nboth side by side")
    else:
        box(x0, 112, 0, 1, tint(c), c)
        parents_rows(x0, x0 + 48)
        caption(x0 + 56, "e.g. 112 units: A in 1–64,\nB in 49–112 (16 shared)")
    # 2x
    c, name = SIZES["2x"]
    x0 = 360
    if mode == "opus":
        header(x0 + 68, f"2×: {name}")
        box(x0, 136, 0, 1, tint(c), c)
        box(x0 + 2, 64, 0.1, 0.8, A_COL)
        box(x0 + 66, 64, 0.1, 0.8, B_COL)
        box(x0 + 130, 4, 0.1, 0.8, SWITCH)
        units(x0 + 34, 0.5, "A")
        units(x0 + 98, 0.5, "B")
        caption(x0 + 68, "Opus' choice: A and B side by side\nplus a 4-unit switch (132 units)")
    else:
        header(x0 + 64, f"2×: {name}")
        box(x0, 128, 0, 1, tint(c), c)
        parents_rows(x0, x0 + 64)
        caption(x0 + 64, "A and B side by side,\nno unit shared (128 units)")


# ---------------------------------------------------------------- samples
TILE, GAP, BAR_OFF, BAR_H, GROUP_GAP, COLS, ROWS = 12, 1.5, 0.9, 1.6, 6, 2, 3


def samples_panel(ax, groups, letter="a"):
    """groups: (header, subheader, size key or None, samples (>= 6 x 144), labels)."""
    group_w = COLS * TILE + (COLS - 1) * GAP
    row_h = TILE + BAR_OFF + BAR_H + 2.2
    for g, (head, sub, size, X, lab) in enumerate(groups):
        x_g = g * (group_w + GROUP_GAP)
        for k in range(COLS * ROWS):
            r, c = divmod(k, COLS)
            x0, y0 = x_g + c * (TILE + GAP), r * row_h
            ax.imshow(np.asarray(X[k]).reshape(12, 12), cmap="gray", vmin=-1, vmax=1, interpolation="nearest",
                      extent=(x0, x0 + TILE, y0 + TILE, y0))
            ax.add_patch(Rectangle((x0, y0 + TILE + BAR_OFF), TILE, BAR_H, color=LABEL_COLOR[int(lab[k])], lw=0))
        chip = dict(boxstyle="round,pad=0.28", fc=tint(SIZES[size][0], 0.3), ec="none") if size else None
        ax.text(x_g + group_w / 2, -9.6, head, ha="center", va="bottom", fontsize=7, color=INK, bbox=chip)
        ax.text(x_g + group_w / 2, -3.0, sub, ha="center", va="bottom", fontsize=6.3, color=MUTED)
    W = len(groups) * (group_w + GROUP_GAP) - GROUP_GAP
    ax.set_xlim(-0.5, W + 0.5)
    ax.set_ylim(ROWS * row_h - 2.2 + 0.5, -17)
    ax.set_aspect("equal")
    ax.set_axis_off()
    title(ax, letter, "First six samples of each network (bar: classifier label)", pad=2)
    ax.legend(handles=[Patch(color=A_COL, label="circle"), Patch(color=B_COL, label="square"),
                       Patch(color=INVALID, label="invalid")], ncol=3, fontsize=6.5, frameon=False,
              loc="lower right", bbox_to_anchor=(1.0, 0.985), handlelength=1.2, handletextpad=0.4, columnspacing=1.0,
              borderaxespad=0)


# ---------------------------------------------------------------- bars
def band(ax, x0, x1, size, label, y=121):
    c, _ = SIZES[size]
    ax.axvspan(x0, x1, facecolor=tint(c), lw=0, zorder=0)
    ax.text((x0 + x1) / 2, y, label, ha="center", va="center", fontsize=6.2, color=INK, linespacing=1.1)


def stacked_bar(ax, x, w, rec, hatch=None):
    c = rec["eval"]["classified_as"]
    bottom = 0
    for v, col in ((c["circle"], A_COL), (c["square"], B_COL), (c["invalid"] + c["triangle"], INVALID)):
        ax.bar(x, 100 * v, w, bottom=bottom, color=col, edgecolor=SURFACE, linewidth=0.8, hatch=hatch, zorder=2)
        bottom += 100 * v
    if ok(rec):
        ax.text(x, 101.5, CHECK, ha="center", va="bottom", fontsize=7, color=INK, zorder=3)


def game_bars(ax, i, w, breakout, asterix):
    """Two bars at group i: Breakout and Asterix score in % of the game's parent (None: no bar)."""
    for off, v, col in ((-w / 2 - 0.03, breakout, A_COL), (w / 2 + 0.03, asterix, B_COL)):
        if v is None:
            continue
        ax.bar(i + off, v, w, color=col, edgecolor=SURFACE, linewidth=0.8, zorder=2)
        ax.text(i + off, v + 1.5, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=5.5,
                color=INK, zorder=3)


def no_answer(ax, i, text="no answer (3 attempts)"):
    ax.text(i, 3, text, ha="center", va="bottom", rotation=90, fontsize=6, color=MUTED)


def shares_axes(ax, ticks):
    ax.axhline(25, color=MUTED, lw=0.6, ls=DASH, zorder=1)
    ax.set_xlim(-0.5, len(ticks) - 0.5)
    ax.set_xticks(range(len(ticks)))
    ax.set_xticklabels(ticks)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("share of 1,000 samples (%)", fontsize=7, color=INK)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])


def score_axes(ax, ticks):
    ax.axhline(100, color=MUTED, lw=0.6, ls=DASH, zorder=1)
    ax.text(-0.45, 101.5, "parent", ha="left", va="bottom", fontsize=6, color=MUTED)
    ax.set_xlim(-0.5, len(ticks) - 0.5)
    ax.set_xticks(range(len(ticks)))
    ax.set_xticklabels(ticks, fontsize=6.3)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("score (% of the parent's score)", fontsize=7, color=INK)
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])


def games_legend(ax):
    ax.legend(handles=[Patch(color=A_COL, label="Breakout (parent A)"), Patch(color=B_COL, label="Asterix (parent B)")],
              fontsize=6.3, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.76), handlelength=1.2,
              handletextpad=0.4)


def check_handle():
    return Line2D([], [], ls="none", marker=CHECK, color=INK, markersize=5, label="meets the success criteria")


def dash_handle():
    return Line2D([], [], color=MUTED, lw=0.6, ls=DASH, label="25 % minimum per shape")


def layout():
    """Figure with the size key on top, the samples panel a) and the bar panels b) and c)."""
    setup()
    fig = plt.figure(figsize=(6.3, 6.5))
    key = fig.add_gridspec(1, 1, left=0.01, right=0.99, top=0.985, bottom=0.855)
    top = fig.add_gridspec(1, 1, left=0.01, right=0.99, top=0.815, bottom=0.53)
    bot = fig.add_gridspec(1, 2, width_ratios=[1.1, 1], wspace=0.27, left=0.085, right=0.985, top=0.45,
                           bottom=0.2)
    return fig, fig.add_subplot(key[0, 0]), fig.add_subplot(top[0, 0]), fig.add_subplot(bot[0, 0]), \
        fig.add_subplot(bot[0, 1])


def style_handle(label, hatch=None):
    """Legend swatch for a bar style (plain or hatched); the hatch is drawn in MUTED so it shows on the swatch."""
    return Patch(facecolor=STYLE_FC, edgecolor=MUTED, lw=0.6, hatch=hatch, label=label)
