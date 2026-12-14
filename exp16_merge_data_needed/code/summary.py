"""Experiment 16: the tables. Reads the records (and Experiment 15's for the pair `shk`), computes nothing new.

python summary.py > ../RESULTS.md
"""
import json, os
import numpy as np

EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E15 = os.path.join(os.path.dirname(EXP), "exp15_theta_loss_barrier")
MARGINS = (0.01, 0.0, 0.02)             # the first is the primary one
BATCH = {"shk": 32, "cross": 32, "vit": 128}
ALIGN_BATCH = {"shk": 32, "cross": 32, "vit": 256}
UNIT = {"shk": "sequences", "cross": "sequences", "vit": "images"}
TITLE = {"shk": "GPT-2, TinyShakespeare, two seeds", "cross": "GPT-2, TinyShakespeare x BookCorpus",
         "vit": "ViT, TinyImageNet, two seeds"}
STARTS = ["scratch", "scratch_reparam", "scratch_canonical", "parent_A", "parent_B", "vanilla_mid",
          "weight_matching_mid", "learned_matching_mid", "theta_r0_mid", "theta_r100_mid"]
NAME15 = {"scratch": "scratch", "parent_A": "parent_A", "vanilla_mid": "vanilla_mid",
          "weight_matching_mid": "weight_matching_mid", "learned_matching_mid": "learned_matching_mid",
          "theta_r0_mid": "lat_lerp_r0_mid", "theta_r100_mid": "lat_lerp_r100_mid"}
PATHS = ["vanilla", "weight_matching", "learned_matching", "theta_r0", "theta_r100"]
TRAIN_SIZE = {"shk": {"shk": 1179}, "cross": {"shk": 1179, "book": 2538}, "vit": {"images": 100000}}


def passes(setting, examples):
    """How often the examples consumed cover the training set (a batch of `cross` is half from each corpus)."""
    if examples is None:
        return "-"
    n = TRAIN_SIZE[setting]
    return " / ".join(f"{examples / len(n) / v:.2f}" for v in n.values())


def load(*p, base=EXP):
    path = os.path.join(base, *p)
    return json.load(open(path)) if os.path.exists(path) else None


# ---------------------------------------------------------------- records in one shape
def parents(setting):
    """{'A': {corpus or 'loss': test loss, ...}, 'B': ...} and the corpora (or ['loss'])."""
    if setting == "shk":
        t = load("gpt2", "curves_theta.json", base=E15)["parents"]
        return {w: {"shk": t[w]["test"]} for w in "AB"}, ["shk"]
    if setting == "vit":
        t = load("vit", "curves_weights.json")
        return ({w: {"loss": t["parents"][w]["loss"], "acc": t["parents"][w]["acc"]} for w in "AB"}, ["loss"]) if t else (None, ["loss"])
    t = load("lm", setting, "curves_weights.json")
    return ({w: dict(t["parents"][w]["test"]) for w in "AB"}, ["shk", "book"]) if t else (None, ["shk", "book"])


def levels(setting):
    """The no-margin level per quantity: the mean of the parents; for two corpora the specialist's loss."""
    par, keys = parents(setting)
    if par is None:
        return None
    if setting.startswith("cross"):
        return {k: min(par[w][k] for w in "AB") for k in keys}
    return {k: float(np.mean([par[w][k] for w in "AB"])) for k in keys}


def row_losses(setting, c):
    """One evaluation of a curve -> {quantity: test loss}."""
    if setting == "vit":
        return {"loss": c["loss"]}
    t = c["test"]
    return dict(t) if isinstance(t, dict) else {"shk": t}


def retrain_records(setting):
    """{start: {protocol: [curve per seed]}}"""
    out = {}
    for start in STARTS:
        rec = None
        if setting == "shk" and start in NAME15:
            rec = load("gpt2", "retrain", NAME15[start] + ".json", base=E15)
        rec = rec or (load("vit", "retrain", start + ".json") if setting == "vit" else load("lm", setting, "retrain", start + ".json"))
        if not rec:
            continue
        out[start] = {}
        for key in sorted(rec["runs"]):
            prot = key.split("/")[0]
            out[start].setdefault(prot, []).append(rec["runs"][key]["curve"])
    return out


def learned_records(setting):
    """[curve per alignment seed], rows {step, ...losses}; None if absent."""
    d = (load("gpt2", "learned_steps.json", base=E15) if setting == "shk" else
         load("vit", "learned_steps.json") if setting == "vit" else load("lm", setting, "learned_steps.json"))
    return [d["runs"][k]["curve"] for k in sorted(d["runs"])] if d else None


def path_records(setting):
    """{path: {lam: {quantity: loss, ...}}} for the 11 points."""
    out = {}
    if setting == "shk":
        w = load("gpt2", "curves_weights.json", base=E15)["paths"]
        t = load("gpt2", "curves_theta.json", base=E15)["paths"]
        src = {"vanilla": w["vanilla"], "weight_matching": w["weight_matching"], "learned_matching": w["learned_matching"],
               "theta_r0": t["lat_lerp_r0"], "theta_r100": t["lat_lerp_r100"]}
        return {p: {k: {"shk": v["test"]} for k, v in d.items() if isinstance(v, dict)} for p, d in src.items()}
    w = load("vit", "curves_weights.json") if setting == "vit" else load("lm", setting, "curves_weights.json")
    t = load("vit", "curves_theta.json") if setting == "vit" else load("lm", setting, "curves_theta.json")
    for d in (w, t):
        for p, pts in (d or {}).get("paths", {}).items():
            out[p] = {k: ({"loss": v["loss"], "acc": v["acc"]} if setting == "vit" else dict(v["test"])) for k, v in pts.items()}
    return out


# ---------------------------------------------------------------- the measure
def first(curve, setting, lev, margin):
    """The first evaluated step at which every quantity is at or below (1 + margin) x its level; None if never."""
    for c in curve:
        r = row_losses(setting, c)
        if all(r[k] <= (1 + margin) * lev[k] for k in lev):
            return c["step"]
    return None


def med(v):
    """Median of the per-seed steps; None ('not reached') if the median run did not reach it."""
    s = sorted(float("inf") if x is None else x for x in v)
    m = s[(len(s) - 1) // 2] if len(s) % 2 else max(s[len(s) // 2 - 1], s[len(s) // 2])   # even: the later of the two
    return None if m == float("inf") else int(m)


def needed(setting, margin=MARGINS[0]):
    """{start: {protocol: [steps per seed], 'best': (protocol, median steps or None), 'examples': ...}} and the
    account of learned matching's own training."""
    lev = levels(setting)
    R = retrain_records(setting)
    out = {}
    for start, prots in R.items():
        per = {p: [first(cv, setting, lev, margin) for cv in curves] for p, curves in prots.items()}
        best = min(per, key=lambda p: (float("inf") if med(per[p]) is None else med(per[p]),
                                       sum(x is None for x in per[p])))      # no median: the schedule reaching more often
        m = med(per[best])
        out[start] = {"per_protocol": per, "best": best, "steps": m,
                      "examples": None if m is None else m * BATCH[setting]}
    L = learned_records(setting)
    align = None
    if L:
        steps = [first(cv, setting, lev, margin) for cv in L]
        total = [cv[-1]["step"] for cv in L]
        m = med(steps)
        align = {"steps": steps, "median": m, "total_steps": total[0],
                 "examples": (m if m is not None else total[0]) * ALIGN_BATCH[setting], "reached": m is not None}
    return out, align


def barrier(setting, path, key):
    par, _ = parents(setting)
    pts = path_records(setting)[path]
    lams = sorted(float(k) for k in pts)
    loss = np.array([pts[f"{l:.1f}"][key] for l in lams])
    line = np.array([l * par["A"][key] + (1 - l) * par["B"][key] for l in lams])
    i = int(np.argmax(loss - line))
    return float((loss - line)[i]), lams[i]


def posthoc(lev):
    """Added after the runs: the cross-corpus starts at a constant 3e-4 without warm-up."""
    recs = {s: load("lm", "cross", "retrain_posthoc", s + ".json") for s in STARTS}
    recs = {s: r for s, r in recs.items() if r}
    if not recs:
        return
    print("**Added after the runs (not in the frozen plan): constant 3e-4 without warm-up.** Steps per seed until "
          "both test losses are within the margin; in brackets the median in sequences.\n")
    print("| Start | Margin 1 % | Margin 0 % | Margin 2 % | Lowest test loss of the run (shk / book, per seed) |")
    print("|---|---|---|---|---|")
    for s, rec in recs.items():
        curves = [rec["runs"][k]["curve"] for k in sorted(rec["runs"])]
        cells = []
        for m in MARGINS:
            v = [first(cv, "cross", lev, m) for cv in curves]
            cells.append(f"{fmt(v)} ({num(None if med(v) is None else med(v) * BATCH['cross'])})")
        low = "; ".join(" / ".join(f"{min(c['test'][d] for c in cv):.3f}" for d in lev) for cv in curves)
        print(f"| `{s}` | " + " | ".join(cells) + f" | {low} |")
    print()


def vit_accuracy(R, par):
    """Secondary measure of the plan: steps until top-1 accuracy is at least 0.99 x the parents' mean accuracy."""
    acc = 0.99 * float(np.mean([par[w]["acc"] for w in "AB"]))
    print(f"**ViT, secondary: steps until top-1 accuracy is at least {100 * acc:.2f} % (0.99 x the parents' mean)**, per "
          "seed; a run ends 2 epochs after it meets the loss level, so \"-\" means not within the run, and the run's "
          "length is given.\n")
    print("| Start | `recipe` | run ended at | `finetune` | run ended at |")
    print("|---|---|---|---|---|")
    for start in STARTS:
        if start not in R:
            continue
        cells = []
        for prot in ("recipe", "finetune"):
            curves = R[start].get(prot, [])
            cells.append(fmt([next((c["step"] for c in cv if c["acc"] >= acc), None) for cv in curves]))
            cells.append(" / ".join(f"{cv[-1]['step']:,}" for cv in curves))
        print(f"| `{start}` | " + " | ".join(cells) + " |")
    ref = load("vit", "scratch", "seed0.json")
    if ref:
        cv = ref["curve"]
        best = max(cv, key=lambda c: c["acc"])
        low = min(cv, key=lambda c: c["loss"])
        hit = next((c for c in cv if c["loss"] <= 1.01 * float(np.mean([par[w]["loss"] for w in "AB"]))), None)
        print(f"\nReference, one run from scratch with the parents' schedule (150 epochs, {cv[-1]['step']:,} steps): best "
              f"accuracy {100 * best['acc']:.2f} % at step {best['step']:,}; lowest test loss {low['loss']:.4f} at step "
              f"{low['step']:,} (accuracy {100 * low['acc']:.2f} %); final {cv[-1]['loss']:.4f}, {100 * cv[-1]['acc']:.2f} %"
              + (f"; within 1 % of the parents' loss first at step {hit['step']:,} ({hit['step'] * BATCH['vit']:,} images, "
                 f"accuracy {100 * hit['acc']:.2f} %)." if hit else "; never within 1 % of the parents' loss."))
    print()


def joint(d):
    v = [x for k, x in d.items() if k not in ("joint", "acc")]
    return float(np.mean(v))


OVERVIEW = [("scratch", "Training from scratch"), ("vanilla", "Weight averaging, no alignment"),
            ("weight_matching", "Weight matching (Theus et al.)"),
            ("learned_matching", "Learned matching (Theus et al.), alignment training + retraining"),
            ("theta_r0", "Theta latents, no refinement"), ("theta_r100", "Theta latents, 100 refinement steps")]


def overview(setting, margin=MARGINS[0]):
    """{method: {'examples': total or None, 'lo', 'hi': over seeds, 'parts': (alignment, retraining) for learned
    matching, 'factor': scratch / total}}. Learned matching is charged its alignment training (all of it if its
    midpoint never meets the criterion) plus the retraining of its final midpoint."""
    N, align = needed(setting, margin)
    out = {}
    for key, _ in OVERVIEW:
        start = "scratch" if key == "scratch" else key + "_mid"
        if start not in N:
            continue
        v = N[start]
        per = [None if x is None else x * BATCH[setting] for x in v["per_protocol"][v["best"]]]
        ex, parts = v["examples"], None
        if key == "learned_matching" and align:
            a_seed = [(align["total_steps"] if x is None else x) * ALIGN_BATCH[setting] for x in align["steps"]]
            parts = (align["examples"], ex, align["reached"])
            per = None if any(x is None for x in per) else [min(a_seed) + min(per), max(a_seed) + max(per)]
            ex = None if ex is None else align["examples"] + ex
        ok = per is not None and all(x is not None for x in per)
        out[key] = {"examples": ex, "lo": min(per) if ok else None, "hi": max(per) if ok else None, "parts": parts}
    base = out["scratch"]["examples"]
    for v in out.values():
        v["factor"] = None if v["examples"] is None or not base else (base / v["examples"] if v["examples"] else float("inf"))
    return out


def vit_accuracy_when_met(margin=MARGINS[0]):
    """ViT: {method: top-1 accuracy at the first evaluation that meets the loss criterion, mean over the seeds, in the
    schedule overview() charges; None if a seed never meets it}, plus 'parents' (their mean). Learned matching is
    read during its alignment training when its final midpoint needs no retraining, as overview() charges it."""
    setting = "vit"
    lev, R = levels(setting), retrain_records(setting)
    N, align = needed(setting, margin)

    def at(curves):
        hit = [(cv, first(cv, setting, lev, margin)) for cv in curves]
        if any(s is None for _, s in hit):
            return None
        return float(np.mean([next(c["acc"] for c in cv if c["step"] == s) for cv, s in hit]))
    out = {}
    for key, _ in OVERVIEW:
        start = "scratch" if key == "scratch" else key + "_mid"
        if start not in N:
            continue
        curves = R[start][N[start]["best"]]
        if key == "learned_matching" and align and align["reached"] and N[start]["steps"] == 0:
            curves = learned_records(setting)
        out[key] = at(curves)
    out["parents"] = float(np.mean([parents(setting)[0][w]["acc"] for w in "AB"]))
    return out


def factor_text(f):
    if f is None:
        return ""
    if f == float("inf"):
        return "no data"
    if abs(f - 1) < 0.005:
        return "1x"
    return f"{f:.0f}x less" if f >= 10 else f"{f:.1f}x less" if f > 1 else f"{1 / f:.1f}x more"


def summary_table(margin=MARGINS[0]):
    sets = [s for s in ("shk", "cross", "vit") if parents(s)[0] is not None and retrain_records(s)]
    O = {s: overview(s, margin) for s in sets}
    print("| Start | " + " | ".join(f"{TITLE[s]} ({UNIT[s]})" for s in sets) + " |")
    print("|" + "---|" * (len(sets) + 1))
    for key, label in OVERVIEW:
        cells = []
        for s in sets:
            v = O[s].get(key)
            if v is None:
                cells.append("not run")
            elif v["examples"] is None:
                cells.append(f"not within {BUDGET_STEPS[s] * BATCH[s]:,}")
            elif v["parts"]:
                a, r, reached = v["parts"]
                cells.append(f"{a:,} + {r:,} = {v['examples']:,} ({factor_text(v['factor'])}"
                             + ("" if reached else "; the alignment training alone never gets there") + ")")
            else:
                cells.append(f"{v['examples']:,}" + ("" if key == "scratch" else f" ({factor_text(v['factor'])})"))
        print(f"| {label} | " + " | ".join(cells) + " |")
    print()


BUDGET_STEPS = {"shk": 800, "cross": 2400, "vit": 15620}


# ---------------------------------------------------------------- printing
def fmt(v):
    return " / ".join("-" if x is None else f"{x:,}" for x in v)


def num(x):
    return "not reached" if x is None else f"{x:,}"


def main():
    print("# Experiment 16: results\n")
    print("Written by `code/summary.py` from the records. lam = weight of parent A. \"Examples\" = training sequences "
          "of 256 tokens or images consumed by gradient steps (steps x batch).\n")
    print("## Summary\n")
    print("Training examples consumed until the test loss is within 1 % of the parents' (median over seeds, the better "
          "of the two schedules of the plan; in brackets the factor to training from scratch). `cross`: within 1 % of "
          "each specialist parent on its corpus, both at once.\n")
    summary_table()
    for m in MARGINS[1:]:
        print(f"The same with a margin of {100 * m:.0f} %:\n")
        summary_table(m)
    for setting in ("shk", "cross", "vit"):
        par, keys = parents(setting)
        if par is None:
            continue
        lev = levels(setting)
        print(f"## {TITLE[setting]} (`{setting}`)\n")
        print("Parents' test loss: " + "; ".join(
            f"{w}: " + ", ".join(f"{k} {par[w][k]:.4f}" for k in keys) + (f", accuracy {100 * par[w]['acc']:.2f} %" if setting == "vit" else "")
            for w in "AB") + ". Level to reach (no margin): " + ", ".join(f"{k} {v:.4f}" for k, v in lev.items()) + ".\n")
        P = path_records(setting)
        if P:
            print("**Test loss along each path**" + (" (per corpus: shk / book)" if len(keys) > 1 else "") +
                  (" (loss; accuracy in %)" if setting == "vit" else "") + "\n")
            lams = [f"{0.1 * i:.1f}" for i in range(11)]
            print("| Path | " + " | ".join(lams) + " | Barrier" + (" (joint loss)" if len(keys) > 1 else "") + " | at lam |")
            print("|" + "---|" * (len(lams) + 3))
            for p in PATHS:
                if p not in P:
                    continue
                if setting == "vit":
                    cells = [f"{P[p][l]['loss']:.3f}; {100 * P[p][l]['acc']:.1f}" for l in lams]
                    b, at = barrier(setting, p, "loss")
                elif len(keys) > 1:
                    cells = [" / ".join(f"{P[p][l][k]:.3f}" for k in keys) for l in lams]
                    par_j = {w: joint(par[w]) for w in "AB"}
                    j = np.array([joint(P[p][l]) for l in lams])
                    line = np.array([float(l) * par_j["A"] + (1 - float(l)) * par_j["B"] for l in lams])
                    i = int(np.argmax(j - line))
                    b, at = float((j - line)[i]), float(lams[i])
                else:
                    cells = [f"{P[p][l][keys[0]]:.3f}" for l in lams]
                    b, at = barrier(setting, p, keys[0])
                print(f"| `{p}` | " + " | ".join(cells) + f" | {b:+.3f} | {at:.1f} |")
            print()
        R = retrain_records(setting)
        if not R:
            continue
        for margin in MARGINS:
            N, align = needed(setting, margin)
            tag = "primary" if margin == MARGINS[0] else "sensitivity"
            print(f"**Training data needed, margin {100 * margin:.0f} % ({tag})**: test loss at or below "
                  + ", ".join(f"{k} {(1 + margin) * v:.4f}" for k, v in lev.items()) + "\n")
            print(f"| Start | Loss at start | Steps, `recipe` (per seed) | Steps, `finetune` (per seed) | Best schedule | "
                  f"Median steps | {UNIT[setting].capitalize()} needed | Passes over the training set"
                  + (" (shk / book)" if setting == "cross" else "") + " |")
            print("|---|---|---|---|---|---|---|---|")
            for start in STARTS:
                if start not in N:
                    continue
                v = N[start]
                c0 = row_losses(setting, R[start][v["best"]][0][0])
                print(f"| `{start}` | " + " / ".join(f"{c0[k]:.3f}" for k in lev) + f" | {fmt(v['per_protocol'].get('recipe', []))} | "
                      f"{fmt(v['per_protocol'].get('finetune', []))} | {v['best']} | {num(v['steps'])} | {num(v['examples'])} | {passes(setting, v['examples'])} |")
            if align:
                lm_mid = N.get("learned_matching_mid")
                extra = lm_mid["examples"] if lm_mid else None
                print(f"\nLearned matching's own training: its lam = 0.5 network meets the criterion after {fmt(align['steps'])} "
                      f"alignment steps (of {align['total_steps']:,}; median {num(align['median'])}), i.e. "
                      f"{align['examples']:,} {UNIT[setting]}" + ("" if align["reached"] else " (never; all of them charged)") +
                      (f"; retraining its final midpoint adds {num(extra)}." if lm_mid else "."))
            print()
        if setting == "cross":
            posthoc(lev)
        if setting == "vit":
            vit_accuracy(R, par)
            print("**ViT: accuracy when the loss criterion (margin 1 %) is first met, and the best accuracy of the run**\n")
            print("| Start | Schedule | Accuracy at that evaluation (per seed, %) | Best accuracy of the run (%) | Run ended at step |")
            print("|---|---|---|---|---|")
            for start in STARTS:
                for prot, curves in R.get(start, {}).items():
                    at = []
                    for cv in curves:
                        s = first(cv, setting, lev, MARGINS[0])
                        at.append("-" if s is None else f"{100 * next(c['acc'] for c in cv if c['step'] == s):.1f}")
                    print(f"| `{start}` | {prot} | " + " / ".join(at) + " | " +
                          " / ".join(f"{100 * max(c['acc'] for c in cv):.1f}" for cv in curves) + " | " +
                          " / ".join(f"{cv[-1]['step']:,}" for cv in curves) + " |")
            print()
            A = vit_accuracy_when_met()
            print("**ViT: accuracy at the point the summary charges** (margin 1 %; mean over the seeds at the first "
                  "evaluation that meets the loss criterion, in the schedule charged; learned matching during its "
                  f"alignment training). Parents: {100 * A['parents']:.1f} %.\n")
            print("| Start | Accuracy (%) |")
            print("|---|---|")
            for key, title in OVERVIEW:
                if key in A:
                    print(f"| {title} | " + ("loss level not reached" if A[key] is None else f"{100 * A[key]:.1f}") + " |")
            print()


if __name__ == "__main__":
    main()
