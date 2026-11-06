"""Print the README's results tables from the score records (reads only; written after the freeze, it changes
nothing in the scoring).

python tables.py
"""
import glob, json, os

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = ["parent_A", "parent_B", "average", "matched_average", "stack_mean", "stack_sum"]


def pct(x):
    return f"{100 * x:.1f}"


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
    print("| Network | Variant | Hidden | Circles % | Squares % | Triangles % | Invalid % | Variety (collapse) | "
          "Provenance: copied % / A cov. % / B cov. % | Verdict | Outcome |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, r in rows():
        e, p, v = r["eval"], r["provenance"], r["verdict"]
        c = e["classified_as"]
        col = []
        for k in ("circle", "square"):
            d = e["variety"][k]
            col.append(f"{k[0]}: " + ("n/a" if d.get("collapse") is None else ("yes" if d["collapse"] else "no")))
        print(f"| {name} | {r['variant']} | {r['read']['hidden']} | {pct(c['circle'])} | {pct(c['square'])} | "
              f"{pct(c['triangle'])} | {pct(c['invalid'])} | {', '.join(col)} | {pct(p['copied_share'])} / "
              f"{pct(p['coverage']['A']['coverage'])} / {pct(p['coverage']['B']['coverage'])} | {p['verdict']} | "
              f"{v['outcome']} |")


if __name__ == "__main__":
    main()
