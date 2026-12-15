"""Experiment 16, added after the runs at the user's request: is the large amount of data that learned matching
needs for the two GPT-2s of different corpora (`cross`) an artefact of the hyper-parameters?

In the frozen runs learned matching was charged its whole alignment training (1,530 steps of 32 sequences, Theus et
al.'s settings: AdamW 3e-4, 5 % warm-up, cosine to zero), because its midpoint never came within 1 % of the two
specialists, plus the retraining of its final midpoint under the better of two schedules. Three things could make
that charge too high, and each is tested here. The plan below was fixed before any of these runs.

  align            1. Learning rate of the alignment training: 1e-4, 3e-4, 1e-3, 3e-3, each for 200 steps (10 warm-up
                      steps, then constant, so that a run of k steps is the first k steps of this run; seed 42).
                      The midpoint is scored on the way and written out after 25, 50, 100 and 200 steps.
                   2. The learning rate with the lowest midpoint loss (mean of the two corpora, test) after 200
                      steps is run for the full 1,530 steps without decay: does the alignment alone reach the
                      specialists once the cosine decay is gone?
  retrain <start>  3. Retraining schedule: peak learning rate 3e-4, 6e-4, 1e-3 x warm-up 0, 30, 120 steps, constant
                      after the warm-up (3e-4 without warm-up exists: retrain_posthoc/), for scratch and the three
                      weight-space midpoints, seed 0; the two schedules that are fastest at seed 0 also get seeds 1
                      and 2. Every start, training from scratch included, gets the same grid.
  early <k>        4. Alignment stopped early: the midpoint after k = 25, 50, 100, 200 alignment steps (of the
                      learning rate with the lowest midpoint loss at that k) is retrained with three seeds under
                      `recipe` and under the best schedule of the weight-matching and of the learned-matching
                      midpoint from 3. Its charge is 32 k sequences plus the retraining.
  report           the tables (-> lm/cross/sweep/RESULTS.md)

The measure is the frozen one: training sequences consumed until the test loss on each corpus is within 1 % of
that corpus's specialist parent, median over three seeds; a start is given its best schedule. Runs of the sweep end
50 steps after the level without margin is met, or after 800 steps (25,600 sequences; scratch needed 16,000).

<glmc env>/bin/python lm_sweep.py align | retrain <start> | early <k> | report
"""
import json, os, sys, time
import numpy as np
import torch
import lm
from cfg import EXP, LM_SETTINGS

SETTING = "cross"
OUT = os.path.join(EXP, "lm", SETTING, "sweep")
ALIGN_LRS, ALIGN_WARMUP, ALIGN_STEPS, ALIGN_LONG, ALIGN_SEED, SNAPS = (1e-4, 3e-4, 1e-3, 3e-3), 10, 200, 1530, 42, (25, 50, 100, 200)
GRID = {f"lr{lr:g}_wu{wu}": {"lr": lr, "warmup": wu, "total": None}
        for lr in (3e-4, 6e-4, 1e-3) for wu in (0, 30, 120) if (lr, wu) != (3e-4, 0)}
FROZEN = {"recipe": {"lr": 3e-4, "warmup": 120, "total": 2400}, "finetune": {"lr": 1e-4, "warmup": 0, "total": None},
          "constant_3e-4": {"lr": 3e-4, "warmup": 0, "total": None}}          # exist with three seeds
STARTS = ("scratch", "vanilla_mid", "weight_matching_mid", "learned_matching_mid")
SEEDS, AFTER, BUDGET, MARGIN, BATCH = (0, 1, 2), 50, 800, 0.01, 32


def logger(name):
    os.makedirs(OUT, exist_ok=True)
    f = open(os.path.join(OUT, name), "a")

    def log(msg):
        print(msg, flush=True)
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        f.flush()
    return log


def summary():
    """This experiment's summary.py (Experiment 15's code folder, which lm_paths puts on the path, has one too)."""
    if "summary16" not in sys.modules:
        import importlib.util
        spec = importlib.util.spec_from_file_location("summary16", os.path.join(EXP, "code", "summary.py"))
        sys.modules["summary16"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules["summary16"])
    return sys.modules["summary16"]


def levels():
    return summary().levels(SETTING)


def first(curve, margin=MARGIN):
    return summary().first(curve, SETTING, levels(), margin)


def snap_name(lr, k):
    return f"learned_lr{lr:g}_k{k}_mid"


# ---------------------------------------------------------------------------------------------- alignment training
def run_align(lr, steps, snaps, log):
    import lm_paths as P
    from transformers import AutoTokenizer, DataCollatorForLanguageModeling, Trainer, TrainingArguments, set_seed
    from cfg import CACHE, TOKENIZER

    class Snap(P.Track):
        """Track, and the midpoint written out as a network at the steps `snaps` (random state left untouched)."""
        saved = {}

        def on_step_end(self, args, state, control, model=None, **kw):
            super().on_step_end(args, state, control, model=model, **kw)
            k = state.global_step
            if k in snaps:
                rng, crng, was = torch.get_rng_state(), torch.cuda.get_rng_state_all(), model.training
                model.eval()
                m = P.W15.materialize(model, 0.5)
                lm.save_state(m.state_dict(), SETTING, snap_name(lr, k))
                self.saved[str(k)] = lm.losses(m, SETTING)["test"]
                model.merger_model.set_sampler(sampler_type=P.SAMPLER)
                model.train(was)
                torch.set_rng_state(rng)
                torch.cuda.set_rng_state_all(crng)
                del m

    set_seed(ALIGN_SEED)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    tok.pad_token = tok.eos_token
    eval_at = set(range(0, 100, 10)) | set(range(100, 400, 25)) | set(range(400, steps + 1, 50)) | {steps}
    args = TrainingArguments(
        output_dir=os.path.join(CACHE, "learned_sweep", f"lr{lr:g}_{steps}"), eval_strategy="no", logging_strategy="no",
        save_strategy="no", max_steps=steps, per_device_train_batch_size=P.BATCH, gradient_accumulation_steps=1,
        learning_rate=lr, lr_scheduler_type="constant_with_warmup", warmup_steps=ALIGN_WARMUP, weight_decay=P.DECAY,
        report_to="none", disable_tqdm=True, seed=ALIGN_SEED)
    model = P.build_merger(SETTING)
    cb = Snap(SETTING, eval_at, log)
    cb.saved = {}
    t0 = time.time()
    trainer = Trainer(model=model, args=args, train_dataset=P.Blocks(P.mixture(SETTING, "train")),
                      data_collator=DataCollatorForLanguageModeling(tokenizer=tok, mlm=False), callbacks=[cb])
    trainer.train()
    rec = {"lr": lr, "warmup_steps": ALIGN_WARMUP, "schedule": "constant after warm-up", "steps": steps, "seed": ALIGN_SEED,
           "curve": cb.curve, "written_out": cb.saved, "seconds": round(time.time() - t0)}
    del model, trainer
    torch.cuda.empty_cache()
    return rec


def test_at(rec, k):
    """The midpoint's test losses after k alignment steps: from the curve, or of the network written out at k."""
    return next((c["test"] for c in rec["curve"] if c["step"] == k), None) or rec["written_out"][str(k)]


def joint_at(rec, k):
    return test_at(rec, k)["joint"]


def align():
    log = logger("align.log")
    path = os.path.join(OUT, "align.json")
    res = json.load(open(path)) if os.path.exists(path) else {"short": {}, "long": {}}
    for lr in ALIGN_LRS:
        if f"lr{lr:g}" not in res["short"]:
            log(f"alignment training, learning rate {lr:g}, {ALIGN_STEPS} steps")
            res["short"][f"lr{lr:g}"] = run_align(lr, ALIGN_STEPS, SNAPS, log)
            lm.dump(res, path)
    ok = {k: joint_at(r, ALIGN_STEPS) for k, r in res["short"].items() if np.isfinite(joint_at(r, ALIGN_STEPS))}
    best = min(ok, key=ok.get)
    log(f"midpoint loss (mean of the corpora, test) after {ALIGN_STEPS} steps: "
        + ", ".join(f"{k} {v:.4f}" for k, v in ok.items()) + f" -> long run at {best}")
    if best not in res["long"]:
        res["long"][best] = run_align(res["short"][best]["lr"], ALIGN_LONG, (), log)
        lm.dump(res, path)


# ------------------------------------------------------------------------------------------------------ retraining
def retrain_runs(start, protocols, seeds, path, log):
    import lm_retrain as R
    R.PROTOCOLS[SETTING], R.AFTER, R.BUDGET[SETTING] = protocols, AFTER, BUDGET
    R.STARTS.setdefault(start, (start, True))               # a written-out midpoint of the merger
    s = LM_SETTINGS[SETTING]
    lev = {d: min(lm.losses(lm.model_from(lm.parent_state(s[w])), SETTING)["test"][d] for w in "AB") for d in s["data"]}
    rec = json.load(open(path)) if os.path.exists(path) else {
        "setting": SETTING, "start": start, "levels_no_margin": lev, "ends_after": AFTER, "budget": BUDGET, "protocols": {},
        "runs": {}}
    for name in protocols:
        rec["protocols"][name] = protocols[name]
        for seed in seeds:
            key = f"{name}/seed{seed}"
            if key in rec["runs"]:
                continue
            t0 = time.time()
            r = rec["runs"][key] = R.run(SETTING, start, name, seed, lev)
            lm.dump(rec, path)
            c = r["curve"]
            log(f"{start} {key}: start " + "/".join(f"{c[0]['test'][d]:.3f}" for d in s["data"]) +
                f", within 1 % after {first(c)} steps, ended at {r['ended_at']}, lowest "
                + "/".join(f"{min(x['test'][d] for x in c):.3f}" for d in s["data"]) + f", {time.time() - t0:.0f} s")
    return rec


def retrain(start):
    log = logger(f"retrain_{start}.log")
    path = os.path.join(OUT, f"retrain_{start}.json")
    rec = retrain_runs(start, GRID, (0,), path, log)
    order = sorted(GRID, key=lambda n: (float("inf") if first(rec["runs"][f"{n}/seed0"]["curve"]) is None
                                        else first(rec["runs"][f"{n}/seed0"]["curve"]), list(GRID).index(n)))
    log(f"{start}: fastest at seed 0: {order[:2]}; they get seeds 1 and 2")
    retrain_runs(start, {n: GRID[n] for n in order[:2]}, (1, 2), path, log)


def schedules(start):
    """{schedule: [steps to the 1 % level per seed]} over the frozen records and the sweep, three seeds each."""
    S = summary()
    out = {}
    for sub in ("retrain", "retrain_posthoc"):
        p = os.path.join(EXP, "lm", SETTING, sub, start + ".json")
        if os.path.exists(p):
            for key, r in json.load(open(p))["runs"].items():
                out.setdefault(key.split("/")[0], []).append(first(r["curve"]))
    for p in (os.path.join(OUT, f"retrain_{start}.json"), os.path.join(OUT, f"early_{start}.json")):
        if os.path.exists(p):
            for key, r in json.load(open(p))["runs"].items():
                out.setdefault(key.split("/")[0], []).append(first(r["curve"]))
    return {n: v for n, v in out.items()}, S


def best_schedule(start):
    """(schedule, median steps) with the fewest median steps among the schedules that have three seeds."""
    sch, S = schedules(start)
    full = {n: S.med(v) for n, v in sch.items() if len(v) == 3}
    full = {n: v for n, v in full.items() if v is not None}
    if not full:
        return None, None
    n = min(full, key=full.get)
    return n, full[n]


def early(k):
    log = logger(f"early_k{k}.log")
    al = json.load(open(os.path.join(OUT, "align.json")))["short"]
    ok = {n: joint_at(r, k) for n, r in al.items() if np.isfinite(joint_at(r, k))}
    lr = al[min(ok, key=ok.get)]["lr"]
    start = snap_name(lr, k)
    names = {"recipe"} | {best_schedule(s)[0] for s in ("weight_matching_mid", "learned_matching_mid")}
    protocols = {n: {**FROZEN, **GRID}[n] for n in sorted(names)}
    log(f"k = {k}: alignment learning rate {lr:g} (midpoint losses at this step: "
        + ", ".join(f"{n} {v:.4f}" for n, v in ok.items()) + f"); schedules {list(protocols)}")
    retrain_runs(start, protocols, SEEDS, os.path.join(OUT, f"early_{start}.json"), log)


# ---------------------------------------------------------------------------------------------------------- report
def report():
    S = summary()
    lev = levels()
    num = lambda x: "not reached" if x is None else f"{x:,}"
    print("# Experiment 16, follow-up: learned matching for the two GPT-2s of different corpora, hyper-parameters swept\n")
    print("Written by `code/lm_sweep.py report`. Levels to reach (1 % margin): "
          + ", ".join(f"{d} {1.01 * v:.3f}" for d, v in lev.items()) + ". Sequences = steps x 32.\n")
    al = json.load(open(os.path.join(OUT, "align.json")))
    print("## 1. Alignment training: learning rate\n")
    print("Midpoint test loss (TinyShakespeare / BookCorpus) after k alignment steps; 10 warm-up steps, then constant.\n")
    ks = (0, 10, 25, 50, 100, 150, 200)
    print("| Learning rate | " + " | ".join(f"k = {k}" for k in ks) + " |")
    print("|---|" + "---|" * len(ks))
    for n, r in al["short"].items():
        print(f"| {r['lr']:g} | " + " | ".join(f"{test_at(r, k)['shk']:.3f} / {test_at(r, k)['book']:.3f}" for k in ks) + " |")
    old = json.load(open(os.path.join(EXP, "lm", SETTING, "learned_steps.json")))["runs"]["seed42"]["curve"]
    row = {c["step"]: c["test"] for c in old}
    print("| 3e-4, frozen run (76 warm-up steps, cosine) | "
          + " | ".join(f"{row[k]['shk']:.3f} / {row[k]['book']:.3f}" if k in row else "" for k in ks) + " |")
    print("\n## 2. Alignment training without decay, full length\n")
    for n, r in al["long"].items():
        ks2 = (200, 400, 600, 800, 1000, 1250, 1530)
        row = {c["step"]: c["test"] for c in r["curve"]}
        print(f"Learning rate {r['lr']:g}, constant after {r['warmup_steps']} warm-up steps; within 1 % of the specialists "
              f"after: {num(first(r['curve']))} steps.\n")
        print("| | " + " | ".join(f"k = {k}" for k in ks2) + " | lowest |")
        print("|---|" + "---|" * (len(ks2) + 1))
        low = min(r["curve"], key=lambda c: c["test"]["joint"])
        print(f"| this run | " + " | ".join(f"{row[k]['shk']:.3f} / {row[k]['book']:.3f}" for k in ks2)
              + f" | {low['test']['shk']:.3f} / {low['test']['book']:.3f} (step {low['step']}) |")
        row = {c["step"]: c["test"] for c in old}
        low = min(old, key=lambda c: c["test"]["joint"])
        print(f"| frozen run (3e-4, cosine) | " + " | ".join(f"{row[k]['shk']:.3f} / {row[k]['book']:.3f}" for k in ks2)
              + f" | {low['test']['shk']:.3f} / {low['test']['book']:.3f} (step {low['step']}) |")
    print("\n## 3. Retraining schedule\n")
    print("Steps until both corpora are within 1 % of their specialist, per seed (seed 0 / 1 / 2; one number: seed 0 "
          "only; - : not within the run).\n")
    names = list(FROZEN) + list(GRID)
    print("| Schedule | " + " | ".join(f"`{s}`" for s in STARTS) + " |")
    print("|---|" + "---|" * len(STARTS))
    sch = {s: schedules(s)[0] for s in STARTS}
    for n in names:
        p = {**FROZEN, **GRID}[n]
        label = f"`{n}`: {p['lr']:g}, warm-up {p['warmup']}" + (", cosine" if p["total"] else "")
        print(f"| {label} | " + " | ".join(" / ".join("-" if x is None else str(x) for x in sch[s].get(n, [])) or "not run"
                                         for s in STARTS) + " |")
    print("\n**Best schedule of each start** (three seeds; median = the middle seed)\n")
    print("| Start | Frozen: better of `recipe` and `finetune` | Best of all schedules | Sequences | Against scratch's best |")
    print("|---|---|---|---|---|")
    best = {s: best_schedule(s) for s in STARTS}
    for s in STARTS:
        fr = {n: S.med(v) for n, v in sch[s].items() if n in ("recipe", "finetune")}
        fr = min((v for v in fr.values() if v is not None), default=None)
        n, m = best[s]
        print(f"| `{s}` | {num(fr)} steps | `{n}`: {num(m)} steps | {num(m * BATCH)} | "
              f"{S.factor_text(best['scratch'][1] / m)} |")
    print("\n## 4. Learned matching in total: alignment stopped after k steps, then retraining\n")
    print("| Alignment | Midpoint loss | Alignment sequences | Retraining: best schedule, steps per seed | Total sequences | Against scratch's best | Against weight matching's best |")
    print("|---|---|---|---|---|---|---|")
    base, wm = best["scratch"][1] * BATCH, best["weight_matching_mid"][1] * BATCH

    def line(label, loss, k, start):
        sc, _ = schedules(start)
        n, m = best_schedule(start)
        tot = None if m is None else k * BATCH + m * BATCH
        print(f"| {label} | {loss} | {k * BATCH:,} | " + ("not reached" if n is None else
              f"`{n}`: " + " / ".join("-" if x is None else str(x) for x in sc[n])) + f" | {num(tot)} | "
              + (f"{S.factor_text(base / tot)} | {S.factor_text(wm / tot)} |" if tot else "| |"))
    w = json.load(open(os.path.join(EXP, "lm", SETTING, "curves_weights.json")))["materialized"]
    line("none (weight matching)", "{shk:.3f} / {book:.3f}".format(**w["weight_matching_mid"]["test"]), 0, "weight_matching_mid")
    for k in SNAPS:
        ok = {n: joint_at(r, k) for n, r in al["short"].items() if np.isfinite(joint_at(r, k))}
        r = al["short"][min(ok, key=ok.get)]
        t = r["written_out"][str(k)]
        if os.path.exists(os.path.join(OUT, f"early_{snap_name(r['lr'], k)}.json")):
            line(f"{k} steps at {r['lr']:g}", f"{t['shk']:.3f} / {t['book']:.3f}", k, snap_name(r["lr"], k))
    line("frozen run, kept checkpoint (step 1,250)", "{shk:.3f} / {book:.3f}".format(**w["learned_matching_mid"]["test"]),
         1250, "learned_matching_mid")
    line("frozen run, whole run charged (1,530 steps)", "{shk:.3f} / {book:.3f}".format(**w["learned_matching_mid"]["test"]),
         1530, "learned_matching_mid")
    print()


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "align":
        align()
    elif cmd == "retrain":
        retrain(sys.argv[2])
    elif cmd == "early":
        early(int(sys.argv[2]))
    else:
        report()
