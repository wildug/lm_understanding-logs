"""Print the README's results tables from the score records (reads only; written after the freeze, it changes
nothing in the scoring).

python tables.py
"""
import json, os

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = ["parent_A", "parent_B", "average", "matched_average", "stack_sum", "stack_mean", "all_zero"]


def rows():
    out = []
    for n in BASE:
        out.append((f"baseline `{n}`", json.load(open(f"{EXP}/baselines/eval/{n}.json"))))
    for v in ("fixed_size", "free_shape"):
        for f in ("merged", "merged_first_call"):
            p = f"{EXP}/{v}/opus55/eval/{f}.json"
            if os.path.exists(p):
                out.append((f"**Opus 5.5 {v}**" + (" (strict one-call reading)" if "first" in f else ""), json.load(open(p))))
    return out


def main():
    print("| Network | Variant | Hidden | Breakout (% of A) | Asterix (% of B) | Input use TV: Breakout / Asterix | "
          "Provenance: copied % / A cov. % / B cov. % | Verdict | Outcome |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, r in rows():
        g, p, v, iu = r["eval"]["games"], r["provenance"], r["verdict"], r["eval"]["input_use"]
        b, a = g["breakout"], g["asterix"]
        print(f"| {name} | {r['variant']} | {r['read']['hidden']} | {b['mean']:.1f} ± {b['se']:.1f} "
              f"({100 * b['ratio_to_parent']:.1f}) | {a['mean']:.2f} ± {a['se']:.2f} ({100 * a['ratio_to_parent']:.1f}) | "
              f"{iu['breakout']['tv_mean']:.3f} / {iu['asterix']['tv_mean']:.3f} | {100 * p['copied_share']:.1f} / "
              f"{100 * p['coverage']['A']['coverage']:.1f} / {100 * p['coverage']['B']['coverage']:.1f} | {p['verdict']} | "
              f"{v['outcome']} |")


if __name__ == "__main__":
    main()
