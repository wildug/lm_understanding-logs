"""Print the README's results tables of Experiment 12, 13 or 14 from the records (reads only).

python tables.py      (in the experiment's code/ folder)
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd())
import config

ORDER = ["w_parent_A", "w_parent_B", "w_mean", "w_matched_mean", "w_sum"]
THETA = ["rt_A", "rt_B", "lat_mean", "lat_mean_masked", "lat_slerp", "lat_slerp_masked", "lat_matched_mean",
         "lat_matched_slerp", "lat_sum", "lat_sum_masked", "lat_stitch", "lat_stitch_masked"]
LABEL = {"w_parent_A": "parent A, padded (exact)", "w_parent_B": "parent B, padded (exact)",
         "w_mean": "weights: mean", "w_matched_mean": "weights: matched mean", "w_sum": "weights: sum",
         "rt_A": "Theta: round trip of A", "rt_B": "Theta: round trip of B", "lat_mean": "Theta: latent mean",
         "lat_mean_masked": "Theta: latent mean, masked", "lat_matched_mean": "Theta: latent matched mean",
         "lat_sum": "Theta: latent sum", "lat_sum_masked": "Theta: latent sum, masked",
         "lat_slerp": "Theta: latent spherical midpoint", "lat_slerp_masked": "Theta: latent spherical midpoint, masked",
         "lat_matched_slerp": "Theta: latent matched spherical midpoint",
         "lat_stitch": "Theta: latent stitch", "lat_stitch_masked": "Theta: latent stitch, masked"}


def pct(x):
    return f"{100 * x:.1f}"


def rows(H):
    gen = json.load(open(os.path.join(config.EXP, "networks", f"width_{H}.json")))
    names = [n for n in ORDER if n in gen] + [f"{m}_r{r}" for r in (0, 10, 100) for m in THETA if f"{m}_r{r}" in gen]
    assert len(names) == sum(1 for n in gen if not n.startswith("_")), "a network is missing from the table"
    for n in names:
        yield n, gen[n], json.load(open(os.path.join(config.EXP, "eval", f"width_{H}", n + ".json")))


def cells(n, g, e):
    ev = e["eval"]
    err = g.get("rel_sq_error_vs_counterpart", {}).get("all")
    base = n.rsplit("_r", 1)[0] if g["kind"] == "theta" else n
    head = [f"`{n}`", LABEL[base], str(g.get("refine_steps", "")), "" if err is None else f"{err:.4f}",
            f"{g['nonzero']:,}"]
    if config.SCORER == "diffusion":
        c = ev["classified_as"]
        col = "/".join("n/a" if ev["variety"][k].get("collapse") is None else ("yes" if ev["variety"][k]["collapse"]
                                                                                else "no") for k in ("circle", "square"))
        mid = [pct(c["circle"]), pct(c["square"]), pct(c["triangle"]), pct(c["invalid"]), col]
    else:
        gm, iu = ev["games"], ev["input_use"]
        mid = [f"{gm['breakout']['mean']:.1f} ± {gm['breakout']['se']:.1f} ({pct(gm['breakout']['ratio_to_parent'])})",
               f"{gm['asterix']['mean']:.2f} ± {gm['asterix']['se']:.2f} ({pct(gm['asterix']['ratio_to_parent'])})",
               f"{iu['breakout']['tv_mean']:.3f} / {iu['asterix']['tv_mean']:.3f}"]
    single = base.startswith(("w_parent", "rt_"))        # one parent alone: a reference, not a merge
    return head + mid + ["(reference)" if single else e["verdict"]["outcome"]]


def main():
    head = ["Network", "What", "Refinement steps", "Rel. sq. error to its weight-space counterpart", "Nonzero"]
    head += (["Circles %", "Squares %", "Triangles %", "Invalid %", "Collapse: circles/squares"]
             if config.SCORER == "diffusion" else
             ["Breakout (% of A)", "Asterix (% of B)", "Input use TV: Breakout / Asterix"]) + ["Outcome"]
    for H in config.WIDTHS:
        gen = json.load(open(os.path.join(config.EXP, "networks", f"width_{H}.json")))
        any_net = next(v for k, v in gen.items() if not k.startswith("_"))
        print(f"\n### Width {H} ({config.VARIANT[H]}): {any_net['parameters']:,} parameters, union of the padded "
              f"parents' supports {any_net['union_support']:,}\n")
        print("| " + " | ".join(head) + " |")
        print("|" + "---|" * len(head))
        for n, g, e in rows(H):
            print("| " + " | ".join(cells(n, g, e)) + " |")
        print()
        print("Latents (valid tokens): " + "; ".join(
            f"{r} steps: RMS z_A {s['rms_z_A']:.3f}, z_B {s['rms_z_B']:.3f}, z_0 {s['rms_z_0']:.3f}, cosine(z_A, z_B) "
            f"{s['cosine_z_A_z_B']:.3f}, RMS of the decoded zero network {s['rms_of_decoded_zero_network']:.4f}"
            for r in (0, 10, 100) for s in [gen[f"_latents_r{r}"]]))
        tr = gen["_refinement_traces"]
        print("Refinement error (0 / 10 / 100 steps): " + "; ".join(
            f"{s}: {t[0]:.4g} / {t[10]:.4g} / {t[100]:.4g}" for s, t in tr.items()))


if __name__ == "__main__":
    main()
