"""Figures of Experiment 15: the loss along interpolation paths between two parents (in weight space, with Theus et
al.'s alignments, and in Theta's latent space) and how much training the network in the middle of a path needs.

<venvs>/kinetix/bin/python figures/barrier.py     writes figures/barrier_gpt2.{pdf,png} and barrier_diffusion.{pdf,png}

Reads the stored records through exp15_theta_loss_barrier/code/summary.py. Colours (figures/style.py for the two
tasks): the ways to merge have the colours of the thesis' Figure 3.5, defined in figures/style.py: orange = weight
matching, blue = learned matching (Theus et al.), dark grey dashed = plain weight averaging, teal = Theta; every
method also has its own marker and line style, and Theta's refinement levels differ by marker only. Checked with
figures/cvd_check.py (see style.py).
"""
import sys
import numpy as np
from style import *

sys.path.insert(0, os.path.join(ROOT, "exp15_theta_loss_barrier", "code"))
import summary as S          # noqa: E402

LEARNED, GOLD, GREY, THETA, SCRATCH = M_LEARNED, M_MATCH, M_AVERAGE, M_THETA, M_SCRATCH   # GOLD: weight matching
LW = 1.2
PATH_STYLE = {      # path -> (label, colour, line style, marker, marker face)
    "vanilla": ("weight averaging", GREY, DASH, "D", GREY),
    "w_lerp": ("weight averaging", GREY, DASH, "D", GREY),
    "weight_matching": ("weight matching (Theus et al.)", GOLD, "-", "v", GOLD),
    "w_matched_lerp": ("weight matching (Git Re-Basin)", GOLD, "-", "v", GOLD),
    "learned_matching": ("learned matching (Theus et al.)", LEARNED, "-", "o", LEARNED),
    "lat_lerp_r0": ("Theta latents, 0 refinement steps", THETA, "-", "s", SURFACE),
    "lat_lerp_r10": ("Theta latents, 10 steps", THETA, "-", "^", SURFACE),
    "lat_lerp_r100": ("Theta latents, 100 steps", THETA, "-", "s", THETA),
    "lat_lerp_delta_r100": ("Theta, 100 steps, exact end points", THETA, DASH, "o", SURFACE),
    "lat_matched_lerp_r100": ("Theta, 100 steps, matched units", THETA, (0, (1, 1)), "v", THETA),
}
ALIGN_STYLE = ("learned matching: training its alignment (c)", LEARNED, DASH, "o", SURFACE)
START_STYLE = {     # start of retraining -> the path it is the midpoint of, or its own style
    "scratch": ("from scratch", SCRATCH, (0, (1, 1)), None, SCRATCH),
    "vanilla_mid": PATH_STYLE["vanilla"], "w_lerp_mid": PATH_STYLE["w_lerp"],
    "weight_matching_mid": PATH_STYLE["weight_matching"], "w_matched_lerp_mid": PATH_STYLE["w_matched_lerp"],
    "learned_matching_mid": PATH_STYLE["learned_matching"],
    "lat_lerp_r0_mid": PATH_STYLE["lat_lerp_r0"], "lat_lerp_r10_mid": PATH_STYLE["lat_lerp_r10"],
    "lat_lerp_r100_mid": PATH_STYLE["lat_lerp_r100"], "lat_lerp_delta_r100_mid": PATH_STYLE["lat_lerp_delta_r100"],
    "lat_matched_lerp_r100_mid": PATH_STYLE["lat_matched_lerp_r100"],
}


def line(ax, x, y, style, **kw):
    label, col, ls, marker, face = style
    return ax.plot(x, y, color=col, ls=ls, lw=LW, marker=marker, ms=3.6, mfc=face, mec=col, mew=0.8, label=label,
                   clip_on=kw.pop("clip_on", True), **kw)[0]


def path_axis(ax, a="A", b="B"):
    """x = 1 - lam: the parent A on the left, B on the right (the layout of Theus et al.'s figures)."""
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xticklabels([a, "0.2", "0.4", "0.6", "0.8", b])
    ax.set_xlabel("position between the parents (share of B)", fontsize=7, color=INK)
    ax.grid(True, ls=(0, (1, 2)), lw=0.4, color=SCRATCH, zorder=0)


def steps_panel(ax, rows, limit, ticks, xlabel):
    """Dot plot: one row per start, one dot per seed at the number of training steps needed; 0 and 'not reached'
    have their own columns left and right of a logarithmic axis."""
    lo, hi = ticks[0], ticks[-1]
    f = lambda v: (np.log10(v) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    x_zero, x_none = -0.16, 1.24
    ax.axvspan(x_none - 0.09, x_none + 0.09, color=BAND_DARK, lw=0, zorder=0)
    ax.axvspan(x_zero - 0.09, x_zero + 0.09, color=BAND, lw=0, zorder=0)
    for i, (label, steps, style) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.axhline(y, color=SCRATCH, lw=0.4, zorder=1)
        xs = sorted(x_none if s is None else x_zero if s == 0 else f(max(s, lo)) for s in steps)
        _, col, _, marker, face = style
        for k, x in enumerate(xs):
            ax.plot(x, y + 0.24 * (k - (len(xs) - 1) / 2), marker=marker or "o", ms=3.8, mfc=face, mec=col, mew=0.9,
                    ls="none", zorder=3, clip_on=False)
        ax.text(x_zero - 0.13, y, label, ha="right", va="center", fontsize=6.3, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xlim(x_zero - 0.09, x_none + 0.09)
    ax.set_xticks([x_zero] + [f(t) for t in ticks] + [x_none])
    ax.set_xticklabels(["0"] + [f"{t:,}" for t in ticks] + ["not\nreached"])
    ax.set_xlabel(xlabel, fontsize=7, color=INK)
    for s in ("left",):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------- GPT-2
def gpt2():
    lams, par, P = S.gpt2_paths()
    R = S.gpt2_retrain()
    x = [1 - l for l in lams]
    level = (par["A"] + par["B"]) / 2
    setup()
    fig = plt.figure(figsize=(6.3, 5.6))
    top = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.865, bottom=0.585, wspace=0.24)
    bot = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.46, bottom=0.085, wspace=0.62, width_ratios=[1, 0.78])
    a, b, c, d = (fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1]), fig.add_subplot(bot[0, 0]),
                  fig.add_subplot(bot[0, 1]))
    shown = [p for p in ("vanilla", "weight_matching", "learned_matching", "lat_lerp_r0", "lat_lerp_r10",
                         "lat_lerp_r100", "lat_lerp_delta_r100") if p in P]
    handles = []
    for ax, zoom in ((a, False), (b, True)):
        for p in shown:
            h = line(ax, x, P[p]["loss"], PATH_STYLE[p])
            if not zoom:
                handles.append(h)
        path_axis(ax, "A\n(seed 0)", "B\n(seed 1)")
        ax.set_ylabel("test loss (nats per token)", fontsize=7, color=INK)
    a.axhline(np.log(50257), color=MUTED, lw=0.6, ls=DASH, zorder=1)
    a.text(0.0, np.log(50257) + 0.1, "uniform guess over the vocabulary", ha="left", va="bottom", fontsize=6,
           color=MUTED)
    a.set_ylim(4.8, 12.2)
    a.set_yticks(range(5, 13))
    lo = min(min(P[p]["loss"]) for p in ("weight_matching", "learned_matching"))
    b.set_ylim(lo - 0.02, lo + 0.25)
    title(a, "a", "Loss along the path between two GPT-2s")
    title(b, "b", "Zoom: the range of Theus et al.'s figure")
    handles.append(Line2D([], [], color=SCRATCH, ls=(0, (1, 1)), lw=LW, label="training from scratch (c)"))
    handles.append(Line2D([], [], color=LEARNED, ls=DASH, lw=LW, marker="o", ms=3.6, mfc=SURFACE, mec=LEARNED, mew=0.8,
                          label=ALIGN_STYLE[0]))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=4, fontsize=6.0, frameon=False,
               handlelength=2.4, columnspacing=1.0, handletextpad=0.5)

    order = [s for s in ("scratch", "vanilla_mid", "weight_matching_mid", "learned_matching_mid", "lat_lerp_r0_mid",
                         "lat_lerp_r10_mid", "lat_lerp_r100_mid", "lat_lerp_delta_r100_mid") if s in R]
    for s in order:
        rec = S.load("gpt2", "retrain", s + ".json")
        curves = [r["curve"] for k, r in sorted(rec["runs"].items()) if k.startswith("recipe/")]
        steps = [p["step"] for p in curves[0]]
        med = np.median([[p["test"] for p in cv] for cv in curves], axis=0)
        st = START_STYLE[s]
        k = order.index(s)
        c.plot(steps, med - level, color=st[1], ls=st[2], lw=LW, zorder=3, marker=st[3], ms=3.4, mfc=st[4],
               mec=st[1], mew=0.8, markevery=(10 + k, 8))
        c.plot(steps[0], med[0] - level, marker=st[3] or "o", ms=3.6, mfc=st[4], mec=st[1], mew=0.8, zorder=4,
               clip_on=False)
    L = S.gpt2_learned()          # the midpoint of learned matching while its alignment is being trained
    if L:
        c.plot(L["steps"], np.median(L["test"], axis=0) - level, color=LEARNED, ls=DASH, lw=LW, zorder=3, marker="o",
               ms=3.4, mfc=SURFACE, mec=LEARNED, mew=0.8, markevery=(2, 4))
    c.axhline(0, color=INK, lw=0.6, zorder=2)
    c.axhspan(-1, 0, color=BAND, lw=0, zorder=0)
    c.text(790, -0.012, "at or below the parents", ha="right", va="top", fontsize=6, color=MUTED)
    c.set_yscale("symlog", linthresh=0.1, linscale=0.7)
    c.set_ylim(-0.12, 7)
    c.set_yticks([-0.1, 0, 0.1, 0.3, 1, 3])
    c.set_yticklabels(["−0.1", "0", "0.1", "0.3", "1", "3"])
    c.set_xlim(0, 800)
    c.set_xlabel("training steps on TinyShakespeare (batches of 32)", fontsize=7, color=INK)
    c.set_ylabel("test loss above the parents' mean", fontsize=7, color=INK)
    c.grid(True, ls=(0, (1, 2)), lw=0.4, color=SCRATCH, zorder=0)
    title(c, "c", "Training the network in the middle")

    rows = [(START_STYLE[s][0].replace(" (Theus et al.)", "").replace("Theta latents, ", "Theta, ")
             .replace(", exact end points", ", exact ends"), R[s]["recipe"]["steps"], START_STYLE[s]) for s in order]
    if L:                         # learned matching: its own training first, then the retraining of its midpoint
        i = order.index("learned_matching_mid")
        rows[i] = ("learned matching, retraining", rows[i][1], rows[i][2])
        rows.insert(i, ("learned matching, aligning", L["first"], ALIGN_STYLE))
    steps_panel(d, rows, 800, [10, 100, 800], "training steps until the parents' test loss\n(3 seeds)")
    title(d, "d", "Training needed", pad=4)
    save(fig, "barrier_gpt2")


# ---------------------------------------------------------------- diffusion
def shares_strip(ax, lams, rec, label):
    """Stacked shares of circles, squares and invalid samples at every point of a path; a tick marks a success."""
    for l, s, o in zip(lams, rec["shares"], rec["outcome"]):
        bottom = 0
        for v, col in ((s["circle"], A_COL), (s["square"], B_COL), (s["invalid"] + s["triangle"], INVALID)):
            ax.bar(1 - l, 100 * v, 0.078, bottom=bottom, color=col, edgecolor=SURFACE, linewidth=0.5, zorder=2)
            bottom += 100 * v
        if o == "success":
            ax.text(1 - l, 102, CHECK, ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 50, 100])
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=5.5)
    ax.text(1.04, 50, label, ha="left", va="center", fontsize=6.3, color=INK, transform=ax.get_yaxis_transform())


def diffusion():
    lams, par, P = S.ddpm_paths()
    R = S.ddpm_retrain()
    x = [1 - l for l in lams]
    setup()
    fig = plt.figure(figsize=(6.3, 5.9))
    a = fig.add_subplot(fig.add_gridspec(1, 1, left=0.075, right=0.47, top=0.9, bottom=0.6)[0, 0])
    strips = fig.add_gridspec(4, 1, left=0.6, right=0.86, top=0.9, bottom=0.635, hspace=0.25)
    bot = fig.add_gridspec(1, 2, left=0.075, right=0.985, top=0.47, bottom=0.085, wspace=0.62, width_ratios=[1, 0.78])
    c, d = fig.add_subplot(bot[0, 0]), fig.add_subplot(bot[0, 1])
    shown = [p for p in ("w_lerp", "w_matched_lerp", "lat_lerp_r0", "lat_lerp_r10", "lat_lerp_r100",
                         "lat_matched_lerp_r100", "lat_lerp_delta_r100") if p in P]
    handles = [line(a, x, P[p]["loss"], PATH_STYLE[p]) for p in shown]
    path_axis(a, "A\n(circles)", "B\n(squares)")
    top = 0.5
    a.set_ylim(0.17, top)
    for p in shown:                                   # paths that leave the frame: say how far
        if P[p]["max"] > top:
            a.text(0.5, top - 0.008, f"0 steps:\nup to {P[p]['max']:.2f}", ha="center", va="top",
                   fontsize=6, color=PATH_STYLE[p][1])
    a.set_ylabel("denoising loss (mean of both shapes)", fontsize=7, color=INK)
    title(a, "a", "Loss along the path between two DDPMs")
    handles.append(Line2D([], [], color=SCRATCH, ls=(0, (1, 1)), lw=LW, label="training from scratch (panel c)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=4, fontsize=6.3, frameon=False,
               handlelength=2.6, columnspacing=1.2, handletextpad=0.5)
    names = [("w_lerp", "weight\naveraging"), ("w_matched_lerp", "weight\nmatching"),
             ("lat_lerp_r100", "Theta,\n100 steps"), ("lat_lerp_delta_r100", "Theta,\nexact ends")]
    for i, (p, label) in enumerate(names):
        ax = fig.add_subplot(strips[i, 0])
        shares_strip(ax, lams, P[p], label)
        if i == 0:
            title(ax, "b", "What the network on the path draws")
        if i == len(names) - 1:
            ax.set_xticks([0, 0.5, 1])
            ax.set_xticklabels(["A", "middle", "B"])
            ax.tick_params(axis="x", length=0)
    fig.text(0.545, 0.768, "share of 1,000 samples (%)", rotation=90, ha="center", va="center", fontsize=7, color=INK)
    fig.legend(handles=[Patch(fc=A_COL, label="circles"), Patch(fc=B_COL, label="squares"),
                        Patch(fc=INVALID, label="neither")],
               loc="upper center", bbox_to_anchor=(0.73, 0.6), ncol=3, fontsize=6.3, frameon=False, handlelength=1.1,
               handletextpad=0.5, columnspacing=1.2)

    order = [s for s in ("scratch", "w_lerp_mid", "w_matched_lerp_mid", "lat_lerp_r0_mid", "lat_lerp_r100_mid",
                         "lat_matched_lerp_r100_mid", "lat_lerp_delta_r100_mid") if s in R]
    ref = np.mean([[p["loss"]["joint"] for p in cv][-1] for cv in R["scratch"]["curves"]])
    for s in order:
        steps = [max(p["step"], 10) for p in R[s]["curves"][0]]      # step 0 is drawn at the left edge
        med = np.median([[p["loss"]["joint"] for p in cv] for cv in R[s]["curves"]], axis=0)
        st = START_STYLE[s]
        c.plot(steps, med, color=st[1], ls=st[2], lw=LW, marker=st[3], ms=3.6, mfc=st[4], mec=st[1], mew=0.8, zorder=3)
    c.axhspan(0.1, S.LOSS_MARGIN * ref, color=BAND, lw=0, zorder=0)
    c.text(0.97, 0.95, "shaded: within 2 % of the loss after\ntraining from scratch for 40,000 steps", ha="right",
           va="top", fontsize=6, color=MUTED, transform=c.transAxes)
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlim(8.5, 48_000)
    c.set_xticks([10, 30, 100, 300, 1_000, 3_000, 10_000, 40_000])
    c.set_xticklabels(["0", "30", "100", "300", "1k", "3k", "10k", "40k"])
    c.set_ylim(0.175, 1.6)
    c.set_yticks([0.2, 0.3, 0.5, 1.0])
    c.set_yticklabels(["0.2", "0.3", "0.5", "1.0"])
    c.minorticks_off()
    c.set_xlabel("training steps on circles and squares together", fontsize=7, color=INK)
    c.set_ylabel("denoising loss (log scale)", fontsize=7, color=INK)
    c.grid(True, ls=(0, (1, 2)), lw=0.4, color=SCRATCH, zorder=0)
    title(c, "c", "Retraining the network in the middle")
    rows = [(START_STYLE[s][0].replace(" (Git Re-Basin)", "").replace("Theta latents, ", "Theta, ")
             .replace(", exact end points", ", exact ends").replace("Theta, 100 steps, matched units", "Theta, matched units"),
             R[s]["steps_loss"], START_STYLE[s]) for s in order]
    steps_panel(d, rows, 40_000, [30, 300, 3_000, 40_000], "training steps until the loss is within 2 %\nof training from scratch (3 seeds; margin chosen after the runs)")
    title(d, "d", "Training needed", pad=4)
    save(fig, "barrier_diffusion")


if __name__ == "__main__":
    gpt2()
    diffusion()
