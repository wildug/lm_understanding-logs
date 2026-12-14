"""Experiment 16, language models, weight-space side: Theus et al.'s three paths between two GPT-2s that may come
from different corpora, and the lam = 0.5 networks for retraining.

  vanilla           lam * A + (1 - lam) * B on the stored weights
  weight_matching   their merger before training (B aligned to A by their weight matching)
  learned_matching  their merger after its alignment was trained here with the settings of their train_merger.py
                    (10 epochs, batch 32, AdamW 3e-4, 5 % warm-up, cosine, weight decay 0.01, coefficient drawn from
                    [0.4, 0.6]); the checkpoint with the lowest validation loss is kept, as their script does
For a pair from two corpora the alignment is trained on both: every TinyShakespeare block twice and every BookCorpus
block once per epoch (2,358 + 2,538 blocks), and the token frequencies given to weight matching are the sum of both
corpora's. During the alignment training the lam = 0.5 network is evaluated on every corpus (learned_steps.json), so
the data that learned matching itself consumes can be counted.

The pair "shk" (two TinyShakespeare seeds) was done in Experiment 15 and is not repeated.

<glmc env>/bin/python lm_paths.py <setting> [seed ...]       setting: cross | cross_same_seed
"""
import json, os, random, sys, time
import numpy as np
import torch
from transformers import (AutoTokenizer, DataCollatorForLanguageModeling, GPT2LMHeadModel, Trainer, TrainerCallback,
                          TrainingArguments, set_seed)
import lm
from cfg import CACHE, E15, EXP, GLMC, LAMS, LM_BLOCKS, LM_PARENTS, LM_SETTINGS, LM_SPLITS, TOKENIZER

sys.path.insert(0, os.path.join(E15, "code"))
import gpt2_weight_paths as W15          # noqa: E402  materialize / rebuild / at (Experiment 15)
glmc_merger = W15.glmc_merger

SEEDS = (42, 43, 44)
EPOCHS, BATCH, LR, WARMUP, DECAY, SAMPLER = 10.0, 32, 3e-4, 0.05, 0.01, "narrow_uniform"
REPEAT = {"shk": 2, "book": 1}           # how often a corpus's blocks enter one epoch of a two-corpus pair


def mixture(setting, split):
    """The training (or validation) blocks of a setting as one tensor on the CPU."""
    data = LM_SETTINGS[setting]["data"]
    parts = [np.load(LM_BLOCKS[d].format(split=split)) for d in data for _ in range(REPEAT[d] if len(data) > 1 else 1)]
    return torch.from_numpy(np.concatenate(parts)).long()


class Blocks(torch.utils.data.Dataset):
    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"input_ids": self.x[i], "attention_mask": torch.ones_like(self.x[i])}


def token_freqs(setting):
    return sum(torch.load(os.path.join(LM_SPLITS[d], "token_freqs.pt"), map_location="cpu").float()
               for d in LM_SETTINGS[setting]["data"])


def build_merger(setting):
    """As build_merger_wrapper in their train_merger.py; the merger starts at weight matching."""
    s = LM_SETTINGS[setting]
    m0 = GPT2LMHeadModel.from_pretrained(LM_PARENTS[s["A"]]).eval()
    m1 = GPT2LMHeadModel.from_pretrained(LM_PARENTS[s["B"]]).eval()
    for m in (m0, m1):
        m.config.attn_implementation = "eager"
        m._attn_implementation = "eager"
    mm = glmc_merger.GPTMerger(m0, m1, token_freqs=token_freqs(setting), permutations_only=False)
    mm.set_sampler(sampler_type=SAMPLER)
    return glmc_merger.GPTMergerWrapper(config=m0.config, merger_model=mm)


def at(wrapper, lam):
    wrapper.merger_model.set_sampler(sampler_type=None, fixed_coeff=float(lam))
    return wrapper


def sweep(setting, fn, log):
    out = {}
    for lam in LAMS:
        out[f"{lam:.1f}"] = lm.losses(fn(lam), setting)
    log("   " + "  ".join(f"{lam:.1f}: " + "/".join(f"{out[f'{lam:.1f}']['test'][d]:.3f}" for d in LM_SETTINGS[setting]["data"])
                         for lam in LAMS))
    return out


class Track(TrainerCallback):
    """Losses of the lam = 0.5 network during the alignment training, and the alignment with the lowest validation
    loss of the Trainer's own evaluation (their rule for the checkpoint they keep). Draws no random numbers."""

    def __init__(self, setting, eval_at, log):
        self.setting, self.eval_at, self.log = setting, eval_at, log
        self.curve, self.best, self.t0 = [], None, None

    def measure(self, model, step):
        was = model.training
        model.eval()
        at(model, 0.5)
        row = {"step": step, "sequences": step * BATCH, **lm.losses(model, self.setting)}
        model.merger_model.set_sampler(sampler_type=SAMPLER)
        model.train(was)
        self.curve.append(row)
        self.log(f"    step {step:4d}: midpoint test " + ", ".join(f"{d} {v:.4f}" for d, v in row["test"].items()))

    def on_train_begin(self, args, state, control, model=None, **kw):
        self.measure(model, 0)
        self.t0 = time.time()

    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step in self.eval_at:
            self.measure(model, state.global_step)

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kw):
        if self.best is None or metrics["eval_loss"] < self.best["eval_loss"]:
            self.best = {"eval_loss": metrics["eval_loss"], "step": state.global_step,
                         "proj": {k: v.detach().clone() for k, v in model.merger_model.proj.items()}}


def train_alignment(setting, seed, log):
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    tok.pad_token = tok.eos_token
    train, val = mixture(setting, "train"), mixture(setting, "validation")
    steps = int(np.ceil(len(train) / BATCH) * EPOCHS)
    eval_at = set(range(0, 100, 10)) | set(range(100, 400, 25)) | set(range(400, steps + 1, 50)) | {steps}
    args = TrainingArguments(
        output_dir=os.path.join(CACHE, "learned", setting, f"seed{seed}"), eval_strategy="steps", eval_steps=50,
        logging_strategy="steps", logging_steps=25, save_strategy="no", num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH, gradient_accumulation_steps=1, learning_rate=LR,
        lr_scheduler_type="cosine", warmup_ratio=WARMUP, weight_decay=DECAY, report_to="none", disable_tqdm=True,
        seed=seed)
    model = build_merger(setting)
    cb = Track(setting, eval_at, log)
    trainer = Trainer(model=model, args=args, train_dataset=Blocks(train), eval_dataset=Blocks(val),
                      data_collator=DataCollatorForLanguageModeling(tokenizer=tok, mlm=False), callbacks=[cb])
    trainer.train()
    with torch.no_grad():                                  # keep the alignment of the best validation loss
        for k, v in cb.best["proj"].items():
            model.merger_model.proj[k].copy_(v)
    hist = trainer.state.log_history
    rec = {"curve": cb.curve, "total_steps": trainer.state.global_step, "blocks_per_epoch": len(train),
           "kept_step": cb.best["step"], "kept_eval_loss": cb.best["eval_loss"],
           "seconds_per_step": round((time.time() - cb.t0) / trainer.state.global_step, 3),
           "eval_log": [[h["step"], h["eval_loss"]] for h in hist if "eval_loss" in h]}
    return model.to(lm.DEVICE).eval(), rec


def main():
    setting = sys.argv[1]
    seeds = [int(a) for a in sys.argv[2:]] or SEEDS
    s = LM_SETTINGS[setting]
    out_dir = os.path.join(EXP, "lm", setting)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "paths.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        logf.flush()
    sa, sb = lm.parent_state(s["A"]), lm.parent_state(s["B"])
    res = {"setting": setting, "A": s["A"], "B": s["B"], "lams": LAMS, "convention": "lam = weight of A",
           "parents": {w: lm.losses(lm.model_from(sd), setting) for w, sd in (("A", sa), ("B", sb))},
           "paths": {}, "materialized": {}}
    log(f"{setting}: A = {s['A']}, B = {s['B']}; parents' test losses {[res['parents'][w]['test'] for w in 'AB']}")

    log("vanilla")
    res["paths"]["vanilla"] = sweep(setting, lambda lam: lm.model_from(lm.lerp_state(sa, sb, lam)), log)
    lm.save_state(lm.lerp_state(sa, sb, 0.5), setting, "vanilla_mid")

    def keep(wrapper, name):
        m = W15.materialize(wrapper, 0.5)
        x = lm.blocks(s["data"][0], "test")[:8]
        diff = float((at(wrapper, 0.5)(input_ids=x).logits - m(input_ids=x).logits).abs().max())
        lm.save_state(m.state_dict(), setting, name)
        res["materialized"][name] = {"max_abs_logit_difference_to_merger": diff, **lm.losses(m, setting),
                                     "parameters": sum(p.numel() for p in m.parameters())}
        log(f"  {name}: written out as a network, logits differ from the merger's by at most {diff:.2g}")

    log("weight matching")
    set_seed(42)
    wrapper = build_merger(setting).to(lm.DEVICE).eval()
    res["paths"]["weight_matching"] = sweep(setting, lambda lam: at(wrapper, lam), log)
    keep(wrapper, "weight_matching_mid")
    lm.dump(res, os.path.join(out_dir, "curves_weights.json"))
    del wrapper
    if setting == "cross_same_seed":                       # this pair: the two static paths only
        return

    learned = {"settings": {"epochs": EPOCHS, "batch": BATCH, "lr": LR, "warmup_ratio": WARMUP, "weight_decay": DECAY,
                            "sampler": SAMPLER, "repeat": REPEAT}, "runs": {}}
    for seed in seeds:
        log(f"learned matching, seed {seed}")
        model, rec = train_alignment(setting, seed, log)
        learned["runs"][f"seed{seed}"] = rec
        log(f"  kept the alignment of step {rec['kept_step']} of {rec['total_steps']} (validation loss "
            f"{rec['kept_eval_loss']:.4f}); {rec['seconds_per_step']} s per step")
        if seed == seeds[0]:                               # the first seed's merger gives the path and the midpoint
            res["paths"]["learned_matching"] = sweep(setting, lambda lam: at(model, lam), log)
            keep(model, "learned_matching_mid")
            res["learned_matching_from"] = {"seed": seed, "kept_step": rec["kept_step"]}
            lm.dump(res, os.path.join(out_dir, "curves_weights.json"))
        lm.dump(learned, os.path.join(out_dir, "learned_steps.json"))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
