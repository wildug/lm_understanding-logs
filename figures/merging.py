"""Figure of the weight-merging experiments 9-11 (Opus 5.5): a size key, generated samples, the diffusion merge against
network size, and the MinAtar merge. Reads only the stored eval records and samples; nothing is recomputed.

<venvs>/kinetix/bin/python figures/merging.py      writes figures/merging.pdf and figures/merging.png
(colours and layout: figures/style.py)
"""
import numpy as np
from style import *


def panel_samples(ax):
    def s(path):
        z = np.load(path)
        return z["samples"], z["label"]
    groups = [("Parent A", "circles", None, *s(f"{E9}/baselines/eval/parent_A_samples.npz")),
              ("Parent B", "squares", None, *s(f"{E9}/baselines/eval/parent_B_samples.npz")),
              ("Opus, 2×", "Exp. 9", "2x", *s(f"{E9}/free_shape/opus55/eval/merged_samples.npz")),
              ("Opus, 1.75×", "Exp. 11", "budget", *s(f"{E11}/width_112/opus55/eval/merged_samples.npz")),
              ("Opus, 1.5×", "Exp. 11", "budget", *s(f"{E11}/width_96/opus55/eval/merged_samples.npz")),
              ("Opus, 1×", "Exp. 9", "1x", *s(f"{E9}/fixed_size/opus55/eval/merged_samples.npz")),
              ("Weight average", "1×, no LLM", "1x", *s(f"{E9}/baselines/eval/average_samples.npz"))]
    samples_panel(ax, groups, "a")


def panel_sizes(ax):
    sizes = [(f"{E9}/fixed_size/opus55/eval/merged.json", None),
             (f"{E11}/width_80/opus55/eval/merged.json", f"{E11}/baselines/eval/opus2x_pruned_80.json"),
             (f"{E11}/width_96/opus55/eval/merged.json", f"{E11}/baselines/eval/opus2x_pruned_96.json"),
             (f"{E11}/width_112/opus55/eval/merged.json", f"{E11}/baselines/eval/opus2x_pruned_112.json"),
             (f"{E9}/free_shape/opus55/eval/merged.json", None)]
    band(ax, -0.5, 0.5, "1x", "fixed\nsize")
    band(ax, 0.5, 3.5, "budget", "width budget\n(Exp. 11)")
    band(ax, 3.5, 4.5, "2x", "free\nshape")
    w = 0.34
    for i, (opus, base) in enumerate(sizes):
        if base is None:
            stacked_bar(ax, i, w, load(opus))
        else:
            stacked_bar(ax, i - w / 2 - 0.03, w, load(opus))
            stacked_bar(ax, i + w / 2 + 0.03, w, load(base), hatch="////")
    shares_axes(ax, ["1×\n64", "1.25×\n80", "1.5×\n96", "1.75×\n112", "2×\n132"])
    ax.set_xlabel("size of the merged network (× one parent; hidden units)", fontsize=7, color=INK)
    title(ax, "b", "Diffusion merge vs. size (Exp. 9, 11)")
    ax.legend(handles=[style_handle("Opus 5.5"),
                       style_handle("Opus' 2× merge, pruned by activations", "////"),
                       check_handle(), dash_handle()],
              ncol=2, fontsize=6.3, frameon=False, loc="upper left", bbox_to_anchor=(-0.16, -0.3), handlelength=1.3,
              handletextpad=0.4, columnspacing=0.8, borderaxespad=0)


def panel_minatar(ax):
    band(ax, -0.5, 2.5, "1x", "fixed size\n(1×, 32 units)")
    band(ax, 2.5, 4.5, "2x", "free shape\n(2×, 64 units)")
    groups = [f"{E10}/baselines/eval/average.json", f"{E10}/baselines/eval/matched_average.json", None,
              f"{E10}/baselines/eval/stack_sum.json", f"{E10}/free_shape/opus55/eval/merged.json"]
    w = 0.34
    for i, path in enumerate(groups):
        if path is None:
            no_answer(ax, i)
            continue
        g = load(path)["eval"]["games"]
        game_bars(ax, i, w, 100 * g["breakout"]["ratio_to_parent"], 100 * g["asterix"]["ratio_to_parent"])
    score_axes(ax, ["weight\naverage", "matched\naverage", "Opus", "stacked,\nno switch", "Opus"])
    title(ax, "c", "MinAtar merge (Exp. 10)")
    games_legend(ax)


def main():
    fig, key, a, b, c = layout()
    size_key(key, "opus")
    panel_samples(a)
    panel_sizes(b)
    panel_minatar(c)
    save(fig, "merging")


if __name__ == "__main__":
    main()
