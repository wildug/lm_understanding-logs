"""Print the table of the post-hoc supplement (supplement.py) from its records (reads only).

python supplement_table.py      (in the experiment's code/ folder)
"""
import json, os, sys

sys.path.insert(0, os.getcwd())
import config

ORDER = ["lat_sum_z0enc", "lat_stitch_z0enc", "lat_stitch_mean", "lat_stitch_slerp", "oracle_rt_sum", "oracle_stitch"]


def main():
    sup = os.path.join(config.EXP, "supplement")
    print("| Width | Network | Refinement steps | Circles % | Squares % | Invalid % | Collapse: circles/squares | "
          "Rel. sq. error to `w_sum`: all | W1 | b1 | W2 | b2 | W3 | b3 | Outcome |")
    print("|" + "---|" * 15)
    for H in config.WIDTHS:
        gen = json.load(open(os.path.join(sup, "networks", f"width_{H}.json")))
        names = [f"{m}{s}_r{r}" for r in (0, 100) for m in ORDER for s in ("", "_masked") if f"{m}{s}_r{r}" in gen]
        assert len(names) == sum(1 for n in gen if not n.startswith("_"))
        for n in names:
            e = json.load(open(os.path.join(sup, "eval", f"width_{H}", n + ".json")))
            ev, c, err = e["eval"], e["eval"]["classified_as"], gen[n]["rel_sq_error_vs_counterpart"]
            col = "/".join("n/a" if ev["variety"][k].get("collapse") is None else
                           ("yes" if ev["variety"][k]["collapse"] else "no") for k in ("circle", "square"))
            out = e["verdict"]["outcome"] + (" (oracle, not a merge)" if n.startswith("oracle") else "")
            print(f"| {H} | `{n}` | {gen[n]['refine_steps']} | {100 * c['circle']:.1f} | {100 * c['square']:.1f} | "
                  f"{100 * c['invalid']:.1f} | {col} | {err['all']:.3f} | " +
                  " | ".join(f"{err[k]:.3f}" for k in ("W1", "b1", "W2", "b2", "W3", "b3")) + f" | {out} |")
        rep = gen["_reproduction_of_main_run"]
        print(f"\nWidth {H}: the re-refined latents decode to the main run's `rt_A_r100` / `rt_B_r100` within "
              f"{rep['A']['max_abs_difference_to_main_run_rt_r100']:.2g} / "
              f"{rep['B']['max_abs_difference_to_main_run_rt_r100']:.2g} (largest absolute difference of a weight).\n")


if __name__ == "__main__":
    main()
