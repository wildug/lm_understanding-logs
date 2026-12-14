"""Figure of the Theta latent-merge experiments 12-14, next to Opus 5.5's merges (Experiments 9-11): a size key,
generated samples, the diffusion merge against network size, and the MinAtar merge. Reads the stored eval records and
figures/data/theta_samples.npz (written by figures/theta_samples.py, checked against the records).

<venvs>/kinetix/bin/python figures/theta.py      writes figures/theta.pdf and figures/theta.png
(colours and layout: figures/style.py)
"""
import glob
import numpy as np
from style import *


def latent_merges():
    """All decoded latent merges of Experiments 12 and 14 (every refinement level, masked or not)."""
    recs = sorted(glob.glob(f"{E12}/eval/width_*/lat_*.json") + glob.glob(f"{E14}/eval/width_*/lat_*.json"))
    shapes = [load(r)["eval"]["classified_as"] for r in recs]
    return len(recs), sum(c["circle"] == 0 and c["square"] == 0 for c in shapes)


def panel_samples(ax):
    z = np.load(os.path.join(ROOT, "figures", "data", "theta_samples.npz"))

    def t(key):
        return z[key + "__samples"], z[key + "__label"]

    def s(path):
        p = np.load(path)
        return p["samples"], p["label"]
    groups = [("Parent A", "circles", None, *s(f"{E9}/baselines/eval/parent_A_samples.npz")),
              ("Parent B", "squares", None, *s(f"{E9}/baselines/eval/parent_B_samples.npz")),
              ("Round trip A", "Theta, A alone", None, *t("rt_A_w64")),
              ("Round trip B", "Theta, B alone", None, *t("rt_B_w64")),
              ("Theta, 2×", "Exp. 12", "2x", *t("merge_w128")),
              ("Theta, 1.75×", "Exp. 14", "budget", *t("merge_w112")),
              ("Theta, 1×", "Exp. 12", "1x", *t("merge_w64"))]
    samples_panel(ax, groups, "a")


def panel_sizes(ax):
    sizes = [(f"{E9}/fixed_size/opus55/eval/merged.json", f"{E12}/eval/width_64/lat_slerp_r100.json"),
             (f"{E11}/width_80/opus55/eval/merged.json", f"{E14}/eval/width_80/lat_stitch_masked_r100.json"),
             (f"{E11}/width_96/opus55/eval/merged.json", f"{E14}/eval/width_96/lat_stitch_masked_r100.json"),
             (f"{E11}/width_112/opus55/eval/merged.json", f"{E14}/eval/width_112/lat_stitch_masked_r100.json"),
             (f"{E9}/free_shape/opus55/eval/merged.json", f"{E12}/eval/width_128/lat_stitch_masked_r100.json")]
    band(ax, -0.5, 0.5, "1x", "fixed\nsize")
    band(ax, 0.5, 3.5, "budget", "width budget\n(Exp. 11, 14)")
    band(ax, 3.5, 4.5, "2x", "free\nshape")
    w = 0.34
    for i, (opus, theta) in enumerate(sizes):
        stacked_bar(ax, i - w / 2 - 0.03, w, load(opus))
        stacked_bar(ax, i + w / 2 + 0.03, w, load(theta), hatch="xxxx")
    shares_axes(ax, ["1×\n64", "1.25×\n80", "1.5×\n96", "1.75×\n112", "2×\n128"])
    ax.set_xlabel("size of the merged network (× one parent; hidden units)", fontsize=7, color=INK)
    title(ax, "b", "Diffusion merge vs. size (Exp. 12, 14)")
    ax.legend(handles=[style_handle("Opus 5.5 (Exp. 9, 11)"),
                       style_handle("Theta-3B, latent merge", "xxxx"),
                       check_handle(), dash_handle()],
              ncol=2, fontsize=6.3, frameon=False, loc="upper left", bbox_to_anchor=(-0.16, -0.3), handlelength=1.3,
              handletextpad=0.4, columnspacing=0.8, borderaxespad=0)


def panel_minatar(ax):
    band(ax, -0.5, 2.5, "1x", "fixed size\n(1×, 32 units)")
    band(ax, 2.5, 5.5, "2x", "free shape\n(2×, 64 units)")

    def pct(path, game):
        return 100 * load(path)["eval"]["games"][game]["ratio_to_parent"]
    w = 0.34
    for i, width, merge in ((0, "width_32", "lat_slerp_r100"), (3, "width_64", "lat_stitch_masked_r100")):
        d = f"{E13}/eval/{width}"
        game_bars(ax, i, w, pct(f"{d}/rt_A_r100.json", "breakout"), pct(f"{d}/rt_B_r100.json", "asterix"))
        game_bars(ax, i + 1, w, pct(f"{d}/{merge}.json", "breakout"), pct(f"{d}/{merge}.json", "asterix"))
    no_answer(ax, 2, "no answer")
    opus = f"{E10}/free_shape/opus55/eval/merged.json"
    game_bars(ax, 5, w, pct(opus, "breakout"), pct(opus, "asterix"))
    score_axes(ax, ["Theta\nround trip", "Theta\nmerge", "Opus", "Theta\nround trip", "Theta\nmerge", "Opus"])
    title(ax, "c", "MinAtar merge (Exp. 13)")
    games_legend(ax)


def main():
    n, n_zero = latent_merges()
    print(f"latent merges of Experiments 12 and 14: {n}, of which {n_zero} draw 0 % circles and 0 % squares")
    fig, key, a, b, c = layout()
    size_key(key, "theta")
    panel_samples(a)
    panel_sizes(b)
    panel_minatar(c)
    save(fig, "theta")


if __name__ == "__main__":
    main()
