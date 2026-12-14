"""Figure of Experiment 16: how much training data the network in the middle of a path needs to be as good as its
parents, for two GPT-2s of one corpus, two GPT-2s of different corpora and two TinyImageNet ViTs.

<venvs>/kinetix/bin/python figures/data_needed.py     writes figures/data_needed.{pdf,png}

Reads the records through exp16_merge_data_needed/code/summary.py. Colours as in figures/barrier.py and the thesis'
Figure 3.5 (figures/style.py): orange = weight matching, blue = learned matching (Theus et al.), dark grey dashed =
plain weight averaging, teal = Theta, light grey = training from scratch; every method also has its own marker and
line style (figures/cvd_check.py).
"""
import importlib.util
import numpy as np
from style import *

spec = importlib.util.spec_from_file_location("summary16", os.path.join(ROOT, "exp16_merge_data_needed", "code", "summary.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

LEARNED, GOLD, GREY, THETA, SCRATCH = M_LEARNED, M_MATCH, M_AVERAGE, M_THETA, M_SCRATCH   # GOLD: weight matching
LW = 1.2
MARGIN = S.MARGINS[0]
SETTINGS = ("shk", "cross", "vit")
HEAD = {"shk": "Two GPT-2s, same corpus\n(TinyShakespeare, seeds 0 and 1)",
        "cross": "Two GPT-2s, different corpora\n(A: TinyShakespeare, B: BookCorpus)",
        "vit": "Two ViTs, same data\n(TinyImageNet, seeds 0 and 42)"}
STYLE = {       # label, colour, line style, marker, marker face
    "vanilla": ("weight averaging", GREY, DASH, "D", GREY),
    "weight_matching": ("weight matching (Theus et al.)", GOLD, "-", "v", GOLD),
    "learned_matching": ("learned matching (Theus et al.)", LEARNED, "-", "o", LEARNED),
    "theta_r0": ("Theta latents, 0 refinement steps", THETA, "-", "s", SURFACE),
    "theta_r100": ("Theta latents, 100 refinement steps", THETA, "-", "s", THETA),
    "align": ("learned matching while its alignment trains", LEARNED, DASH, "o", SURFACE),
    "scratch": ("training from scratch", SCRATCH, (0, (1, 1)), "o", SCRATCH),
    "scratch_form": ("from scratch, merger's form", SCRATCH, (0, (1, 1)), "v", SURFACE),
    "parent": ("a parent, trained on", MUTED, (0, (3, 1, 1, 1)), "x", MUTED),
}
START = {"scratch": "scratch", "scratch_reparam": "scratch_form", "scratch_canonical": "scratch_form",
         "parent_A": "parent", "parent_B": "parent", "vanilla_mid": "vanilla", "weight_matching_mid": "weight_matching",
         "learned_matching_mid": "learned_matching", "theta_r0_mid": "theta_r0", "theta_r100_mid": "theta_r100"}
ROWS = [("scratch", "from scratch"), ("scratch_form", "from scratch, merger's form"), ("vanilla_mid", "weight averaging"),
        ("weight_matching_mid", "weight matching"), ("align", "learned matching: aligning"),
        ("learned_matching_mid", "learned matching: retraining"), ("theta_r0_mid", "Theta, 0 refinement steps"),
        ("theta_r100_mid", "Theta, 100 refinement steps"), ("parent_A", "parent A (control)"), ("parent_B", "parent B (control)")]
CURVES = ["scratch", "vanilla_mid", "weight_matching_mid", "learned_matching_mid", "theta_r0_mid", "theta_r100_mid"]


def excess(setting, losses, lev):
    """The test loss above the level to reach; with two corpora the larger of the two differences."""
    return max(losses[k] - lev[k] for k in lev)


def mark(ax, x, y, st, **kw):
    return ax.plot(x, y, color=st[1], ls=st[2], lw=LW, marker=st[3], ms=3.4, mfc=st[4], mec=st[1], mew=0.8, **kw)[0]


def loss_axis(ax, lev, first):
    ax.axhline(0, color=INK, lw=0.6, zorder=2)
    ax.axhspan(-1, MARGIN * min(lev.values()), color=BAND, lw=0, zorder=0)
    ax.set_yscale("symlog", linthresh=0.1, linscale=0.7)
    ax.set_ylim(-0.5, 25)
    ax.set_yticks([-0.3, -0.1, 0, 0.1, 0.3, 1, 3, 10])
    ax.set_yticklabels(["−0.3", "−0.1", "0", "0.1", "0.3", "1", "3", "10"] if first else [])
    ax.grid(True, ls=(0, (1, 2)), lw=0.4, color=SCRATCH, zorder=0)


def needed_panel(ax, setting, rows, ticks, first):
    """One dot per seed at the number of training examples needed; 0 and 'not reached' have their own columns."""
    lo, hi = ticks[0], ticks[-1]
    f = lambda v: (np.log10(v) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    x_zero, x_none = -0.2, 1.22
    ax.axvspan(x_none - 0.11, x_none + 0.11, color=BAND_DARK, lw=0, zorder=0)
    ax.axvspan(x_zero - 0.11, x_zero + 0.11, color=BAND, lw=0, zorder=0)
    for i, (label, values, st) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.axhline(y, color=SCRATCH, lw=0.4, zorder=1)
        if values is None:
            ax.text(0.5, y, "not run", ha="center", va="center", fontsize=5.5, color=MUTED,
                    bbox=dict(fc=SURFACE, ec="none", pad=0.8))
        else:
            xs = sorted(x_none if v is None else x_zero if v == 0 else f(max(v, lo)) for v in values)
            for k, x in enumerate(xs):
                ax.plot(x, y + 0.24 * (k - (len(xs) - 1) / 2), marker=st[3], ms=3.8, mfc=st[4], mec=st[1], mew=0.9,
                        ls="none", zorder=3, clip_on=False)
        if first:
            ax.text(x_zero - 0.17, y, label, ha="right", va="center", fontsize=6.3, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xlim(x_zero - 0.11, x_none + 0.11)
    ax.set_xticks([x_zero] + [f(t) for t in ticks] + [x_none])
    ax.set_xticklabels(["0"] + [short(t) for t in ticks] + ["not\nreached"], fontsize=6)
    ax.spines["left"].set_visible(False)


def short(t):
    return f"{t / 1e6:.3g}M" if t >= 1e6 else f"{t / 1e3:.3g}k" if t >= 1e3 else f"{t:g}"


HEAD_SHORT = {"shk": "Two GPT-2s, same corpus\n(TinyShakespeare)", "cross": "Two GPT-2s, different corpora\n(TinyShakespeare, BookCorpus)",
              "vit": "Two ViTs, same data\n(TinyImageNet)"}


def main():
    setup()
    fig = plt.figure(figsize=(6.3, 7.4))
    g1 = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.855, bottom=0.675, wspace=0.1)
    g2 = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.585, bottom=0.405, wspace=0.1)
    g3 = fig.add_gridspec(1, 3, left=0.3, right=0.985, top=0.315, bottom=0.065, wspace=0.12)
    legend = {}
    for j, setting in enumerate(SETTINGS):
        par, keys = S.parents(setting)
        a, b, c = fig.add_subplot(g1[0, j]), fig.add_subplot(g2[0, j]), fig.add_subplot(g3[0, j])
        a.text(0.5, 1.2, HEAD[setting], transform=a.transAxes, ha="center", va="bottom", fontsize=7.5, color=INK,
               linespacing=1.25)
        if par is None:
            for ax in (a, b, c):
                ax.set_axis_off()
            continue
        lev = S.levels(setting)
        unit, batch = S.UNIT[setting], S.BATCH[setting]
        # ---- a: the loss along the paths
        P = S.path_records(setting)
        for p in ("vanilla", "weight_matching", "learned_matching", "theta_r0", "theta_r100"):
            if p in P:
                lams = sorted(float(k) for k in P[p])
                legend[p] = mark(a, [1 - l for l in lams], [excess(setting, P[p][f"{l:.1f}"], lev) for l in lams], STYLE[p],
                                 label=STYLE[p][0], zorder=3)
        loss_axis(a, lev, j == 0)
        a.set_xlim(-0.04, 1.04)
        a.set_xticks(np.linspace(0, 1, 6))
        a.set_xticklabels(["A", "0.2", "0.4", "0.6", "0.8", "B"])
        a.set_xlabel("share of parent B in the mix", fontsize=6.5, color=INK)
        if len(keys) > 1:
            for ax in (a, b):
                ax.text(0.97, 0.03, "the worse of the two corpora", transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=5.8, color=MUTED)
        # ---- b: training the network in the middle (median over seeds, the better schedule of each start)
        R = S.retrain_records(setting)
        N, align = S.needed(setting, MARGIN)
        x_first = None
        for start in CURVES:
            if start not in R:
                continue
            curves = R[start][N[start]["best"]]
            n = min(len(cv) for cv in curves)
            xs = [cv["step"] * batch for cv in curves[0][:n]]
            ys = np.median([[excess(setting, S.row_losses(setting, r), lev) for r in cv[:n]] for cv in curves], axis=0)
            st = STYLE[START[start]]
            h = mark(b, xs, ys, st, zorder=3, markevery=(0, max(1, n // 7)))
            legend.setdefault(START[start], h)
            x_first = xs[1] if x_first is None else min(x_first, xs[1])
        L = S.learned_records(setting)
        if L:
            n = min(len(cv) for cv in L)
            xs = [r["step"] * S.ALIGN_BATCH[setting] for r in L[0][:n]]
            ys = np.median([[excess(setting, S.row_losses(setting, r), lev) for r in cv[:n]] for cv in L], axis=0)
            legend["align"] = mark(b, xs, ys, STYLE["align"], zorder=3, markevery=(0, max(1, n // 7)))
            x_first = xs[1] if x_first is None else min(x_first, xs[1])
        loss_axis(b, lev, j == 0)
        if x_first:
            b.set_xscale("symlog", linthresh=x_first, linscale=0.35)
            b.set_xlim(0, b.get_xlim()[1])
            ticks = [t for t in (1e3, 1e4, 1e5, 1e6) if x_first <= t <= b.get_xlim()[1]]
            b.set_xticks([0] + ticks)
            b.set_xticklabels(["0"] + [short(t) for t in ticks])
            b.minorticks_off()
        b.set_xlabel(f"training {unit} consumed", fontsize=6.5, color=INK)
        # ---- c: the data needed
        rows = []
        for key, label in ROWS:
            if key == "align":
                rows.append((label, None if not align else [None if s is None else s * S.ALIGN_BATCH[setting]
                                                            for s in align["steps"]], STYLE["align"]))
                continue
            starts = [key] if key != "scratch_form" else ["scratch_reparam", "scratch_canonical"]
            got = next((s for s in starts if s in N), None)
            st = STYLE[START[starts[0]]]
            rows.append((label, None if got is None else [None if s is None else s * batch
                                                          for s in N[got]["per_protocol"][N[got]["best"]]], st))
        ticks = {"shk": [300, 3000, 30000], "cross": [300, 5000, 80000], "vit": [1e4, 1e5, 2e6]}[setting]
        needed_panel(c, setting, rows, ticks, j == 0)
        c.set_xlabel(f"training {unit} needed", fontsize=6.5, color=INK)
        if j == 0:
            a.set_ylabel("test loss above the parents'", fontsize=7, color=INK)
            b.set_ylabel("test loss above the parents'", fontsize=7, color=INK)
            title(a, "a", "Loss along the path between the two parents", pad=4)
            title(b, "b", "Training the network in the middle of each path", pad=4)
            c.text(-0.2 - 0.17, len(rows) - 0.05, "c)  Training data needed", ha="right", va="bottom", fontsize=8.5, color=INK)
    order = ["vanilla", "weight_matching", "learned_matching", "align", "theta_r0", "theta_r100", "scratch"]
    fig.legend(handles=[Line2D([], [], color=STYLE[k][1], ls=STYLE[k][2], lw=LW, marker=STYLE[k][3], ms=3.6, mfc=STYLE[k][4],
                               mec=STYLE[k][1], mew=0.8, label=STYLE[k][0]) for k in order if k in legend] +
               [Patch(color=BAND, label="comparable to the parents (within 1 %)")],
               loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=3, fontsize=6.2, frameon=False, handlelength=2.6,
               columnspacing=1.2, handletextpad=0.5)
    save(fig, "data_needed")


def summary():
    """One row per way to merge, one panel per pair: the training data needed relative to training from scratch. The
    ViT panel has a second column: the top-1 accuracy at the evaluation that first meets the loss criterion."""
    setup()
    rows = [("vanilla", "weight averaging"), ("weight_matching", "weight matching"),
            ("learned_matching", "learned matching\n(alignment training + retraining)"),
            ("theta_r0", "Theta latents,\nno refinement"), ("theta_r100", "Theta latents,\n100 refinement steps")]
    fig = plt.figure(figsize=(6.3, 2.75))
    lo, hi, edge = 0.004, 7, 900          # the data live in [lo, hi]; the values are written right of it
    decades, extra = np.log10(edge / lo), 1.45          # the ViT panel is wider by its accuracy column
    gs = fig.add_gridspec(1, 3, left=0.2, right=0.995, top=0.74, bottom=0.2, wspace=0.06,
                          width_ratios=[decades, decades, decades + extra])
    for j, setting in enumerate(SETTINGS):
        ax = fig.add_subplot(gs[0, j])
        O = S.overview(setting, MARGIN)
        acc = S.vit_accuracy_when_met(MARGIN) if setting == "vit" else None
        right = edge * 10 ** extra if acc else edge
        base, unit = O["scratch"]["examples"], S.UNIT[setting]
        ax.axvspan(lo, 1, color=BAND, lw=0, zorder=0)
        ax.axvline(1, color=INK, lw=0.7, zorder=2)
        for i, (key, label) in enumerate(rows):
            y = len(rows) - 1 - i
            st = STYLE[key]
            v = O.get(key)
            if j == 0:
                ax.text(-0.06, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.5,
                        color=INK, linespacing=1.15)
            if v is None:
                text = "not run"
            elif v["examples"] is None:
                ax.plot(hi * 0.8, y, marker="x", ms=4.5, mec=st[1], mew=1.1, ls="none", zorder=4)
                ax.plot([1, hi * 0.8], [y, y], color=st[1], lw=1.4, ls=(0, (1, 1.2)), zorder=3)
                text = "not reached"
            else:
                x = v["examples"] / base
                ax.plot([x, 1], [y, y], color=st[1], lw=1.6, zorder=3, solid_capstyle="butt")
                if v["lo"] is not None and v["hi"] > v["lo"]:
                    ax.plot([v["lo"] / base, v["hi"] / base], [y, y], color=INK, lw=0.6, zorder=4, marker="|", ms=3.5, mew=0.6)
                ax.plot(x, y, marker=st[3], ms=5.2, mfc=st[4], mec=st[1], mew=1.0, ls="none", zorder=5)
                text = f"{short(v['examples'])}\n{S.factor_text(v['factor']).replace('x', '×')}"
            ax.text(edge * 0.83, y, text, ha="right", va="center", fontsize=6.0, color=INK, linespacing=1.15)
            if acc:
                ax.text(right * 0.83, y, "–" if acc.get(key) is None else f"{100 * acc[key]:.1f} %", ha="right",
                        va="center", fontsize=6.0, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(lo, right)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks([])
        ax.set_xticks([0.01, 0.1, 1])
        ax.set_xticklabels(["1/100", "1/10", "1"])
        ax.minorticks_off()
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_bounds(lo, hi)
        for y in range(len(rows)):
            ax.axhline(y + 0.5, color=SCRATCH, lw=0.4, zorder=1) if y < len(rows) - 1 else None
        ax.text(1, len(rows) - 0.36, "from scratch", ha="center", va="bottom", fontsize=5.8, color=MUTED)
        if j == 0:
            ax.text(lo * 1.2, -0.52, "← less data", ha="left", va="bottom", fontsize=5.8, color=MUTED)
        if acc:
            ax.text(right * 0.83, len(rows) - 0.36, "accuracy", ha="right", va="bottom", fontsize=5.8, color=MUTED)
            ax.text(right * 0.83, -0.68, f"parents: {100 * acc['parents']:.1f} %\nfrom scratch: {100 * acc['scratch']:.1f} %",
                    ha="right", va="top", fontsize=5.8, color=MUTED, linespacing=1.2, clip_on=False)
        ax.set_title(HEAD_SHORT[setting] + f"\nfrom scratch: {short(base)} {unit}", fontsize=6.8, color=INK, pad=13,
                     linespacing=1.25)
        ax.set_xlabel("data needed, as a share of\ntraining from scratch", fontsize=6.5, color=INK,
                      x=0.36 * decades / np.log10(right / lo))
    fig.text(0.005, 0.99, "Training data until the test loss is within 1 % of the parents'", ha="left", va="top",
             fontsize=8.5, color=INK)
    save(fig, "data_needed_summary")


def cross_paths():
    """The pair of different corpora, each corpus by itself: every path ends at the parents, and each parent is good
    on its own corpus only (panel a of the main figure shows the worse of the two corpora)."""
    setup()
    P = S.path_records("cross")
    par, keys = S.parents("cross")
    fig = plt.figure(figsize=(6.3, 2.9))
    gs = fig.add_gridspec(1, 2, left=0.075, right=0.99, top=0.74, bottom=0.2, wspace=0.12)
    names = {"shk": "Test loss on TinyShakespeare", "book": "Test loss on BookCorpus"}
    handles = []
    for j, key in enumerate(keys):
        ax = fig.add_subplot(gs[0, j])
        for p in ("vanilla", "weight_matching", "learned_matching", "theta_r0", "theta_r100"):
            if p not in P:
                continue
            lams = sorted(float(k) for k in P[p])
            h = mark(ax, [1 - l for l in lams], [P[p][f"{l:.1f}"][key] for l in lams], STYLE[p], label=STYLE[p][0], zorder=3)
            if j == 0:
                handles.append(h)
        own = "A" if key == "shk" else "B"
        ax.axhline(par[own][key], color=INK, lw=0.6, zorder=2)
        ax.text(0.5, par[own][key] - 0.12, f"the parent trained on this corpus ({own}): {par[own][key]:.2f}", ha="center",
                va="top", fontsize=6, color=MUTED)
        ax.set_ylim(4.3, 11.3)
        ax.set_yticks(range(5, 12))
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("test loss (nats per token)", fontsize=7, color=INK)
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_xticklabels(["A", "0.2", "0.4", "0.6", "0.8", "B"])
        ax.set_xlabel("share of parent B in the mix\n(A: trained on TinyShakespeare, B: trained on BookCorpus)", fontsize=6.5,
                      color=INK)
        ax.grid(True, ls=(0, (1, 2)), lw=0.4, color=SCRATCH, zorder=0)
        title(ax, "ab"[j], names[key], pad=4)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=3, fontsize=6.2, frameon=False,
               handlelength=2.6, columnspacing=1.2, handletextpad=0.5)
    save(fig, "data_needed_cross_paths")


if __name__ == "__main__":
    main()
    summary()
    cross_paths()
