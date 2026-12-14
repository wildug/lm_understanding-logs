"""Experiment 15, added after the runs: how many training steps does learned matching itself need?

Theus et al.'s learned matching trains its alignment (orthogonal maps and permutations) on the training split before
any interpolation. The stored merger is the checkpoint of step 250 of a 370-step run. This script repeats that
training with their settings (their train_merger.py: 10 epochs = 370 steps, batch 32, AdamW 3e-4, 5 % warm-up,
cosine, weight decay 0.01, coefficient sampled uniformly in [0.4, 0.6]) and records the test loss of the lam = 0.5
network every few steps, so that "steps until the midpoint is at the parents' test loss" can be put next to the
retraining steps of the other midpoints. Seed 42 is their run; its logged losses are compared with the ones stored
in their repository. Nothing is written into their repository (the splits come from this experiment's cache, no
checkpoints are saved).

<glmc env>/bin/python gpt2_learned_steps.py [seed ...]
"""
import json, os, sys, time
import torch
from transformers import (AutoTokenizer, DataCollatorForLanguageModeling, GPT2LMHeadModel, Trainer, TrainerCallback,
                          TrainingArguments, set_seed)
import gpt2_common as g
from paths import CACHE, EXP, GLMC, GPT2_A, GPT2_B, GPT2_MERGER_META, TOKENIZER

sys.path.insert(0, GLMC)
import merger as glmc_merger            # noqa: E402  (Theus et al.'s code, read only)

SEEDS = (42, 43, 44)
EPOCHS, BATCH, LR, WARMUP, DECAY = 10.0, 32, 3e-4, 0.05, 0.01      # merge_meta.json of the stored run
EVAL_AT = set(range(0, 100, 10)) | set(range(100, 371, 25)) | {370}
STORED_STATE = os.path.join(GLMC, "merged_residuals_ablation", "merge_seed_0_1_baseline", "checkpoint-370",
                            "trainer_state.json")
OUT = os.path.join(EXP, "gpt2", "learned_steps.json")


class Blocks(torch.utils.data.Dataset):
    def __init__(self, split):
        self.x = g.blocks(split).long()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"input_ids": self.x[i], "attention_mask": torch.ones_like(self.x[i])}


def build(meta):
    """As build_merger_wrapper in their train_merger.py."""
    m0, m1 = GPT2LMHeadModel.from_pretrained(GPT2_A).eval(), GPT2LMHeadModel.from_pretrained(GPT2_B).eval()
    for m in (m0, m1):
        m.config.attn_implementation = "eager"
        m._attn_implementation = "eager"
    freqs = torch.load(os.path.join(GLMC, meta["token_freqs_path"]), map_location="cpu")
    mm = glmc_merger.GPTMerger(m0, m1, token_freqs=freqs, permutations_only=False)
    mm.set_sampler(sampler_type=meta["sampler"])
    return glmc_merger.GPTMergerWrapper(config=m0.config, merger_model=mm)


class Midpoint(TrainerCallback):
    """Test and validation loss of the lam = 0.5 network. Uses no random numbers, so the run is not disturbed."""

    def __init__(self, sampler):
        self.sampler, self.curve, self.t0 = sampler, [], None

    def measure(self, model, step):
        was = model.training
        model.eval()
        model.merger_model.set_sampler(sampler_type=None, fixed_coeff=0.5)
        with torch.no_grad():
            row = {"step": step, "test": g.loss_of(model, "test"), "validation": g.loss_of(model, "validation"),
                   "seconds": None if self.t0 is None else round(time.time() - self.t0, 1)}
        model.merger_model.set_sampler(sampler_type=self.sampler)
        model.train(was)
        self.curve.append(row)
        print(f"  step {step:3d}: midpoint test {row['test']:.4f}, validation {row['validation']:.4f}", flush=True)

    def on_train_begin(self, args, state, control, model=None, **kw):
        self.measure(model, 0)
        self.t0 = time.time()

    def on_step_end(self, args, state, control, model=None, **kw):
        if state.global_step in EVAL_AT:
            self.measure(model, state.global_step)


def run(seed, meta, level):
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    tok.pad_token = tok.eos_token
    args = TrainingArguments(
        output_dir=os.path.join(CACHE, "learned_steps", f"seed{seed}"), eval_strategy="steps", eval_steps=50,
        logging_strategy="steps", logging_steps=25, save_strategy="no", num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH, gradient_accumulation_steps=1, learning_rate=LR,
        lr_scheduler_type="cosine", warmup_ratio=WARMUP, weight_decay=DECAY, report_to="none", disable_tqdm=True,
        seed=42 if seed == 42 else seed)        # their script leaves the Trainer's own seed at its default, 42
    model = build(meta)
    cb = Midpoint(meta["sampler"])
    trainer = Trainer(model=model, args=args, train_dataset=Blocks("train"), eval_dataset=Blocks("validation"),
                      data_collator=DataCollatorForLanguageModeling(tokenizer=tok, mlm=False), callbacks=[cb])
    trainer.train()
    hist = trainer.state.log_history
    first = next((c["step"] for c in cb.curve if c["test"] <= level), None)
    return {"curve": cb.curve, "steps_to_parents_test_loss": first, "total_steps": trainer.state.global_step,
            "seconds_per_step": round(cb.curve[-1]["seconds"] / trainer.state.global_step, 3),
            "train_log": [[h["step"], h["loss"]] for h in hist if "loss" in h],
            "eval_log": [[h["step"], h["eval_loss"]] for h in hist if "eval_loss" in h]}


def main():
    meta = json.load(open(GPT2_MERGER_META))
    assert meta["hparams"]["epochs"] == EPOCHS and meta["hparams"]["lr"] == LR and meta["hparams"]["batch_size"] == BATCH
    seeds = [int(a) for a in sys.argv[1:]] or SEEDS
    level = (g.loss_of_state(g.parent_state("A")) + g.loss_of_state(g.parent_state("B"))) / 2
    out = json.load(open(OUT)) if os.path.exists(OUT) else {"runs": {}}
    out.update({"parents_mean_test_loss": level, "evaluated_at": sorted(EVAL_AT),
                "settings": {"epochs": EPOCHS, "batch": BATCH, "lr": LR, "warmup_ratio": WARMUP,
                             "weight_decay": DECAY, "sampler": meta["sampler"]}})
    for seed in seeds:
        print(f"seed {seed}", flush=True)
        out["runs"][f"seed{seed}"] = r = run(seed, meta, level)
        print(f"  parents' test loss ({level:.4f}) after {r['steps_to_parents_test_loss']} steps of alignment training; "
              f"{r['seconds_per_step']} s per step", flush=True)
        if seed == 42:      # their run: compare the losses the Trainer logged with the ones stored in their repository
            st = json.load(open(STORED_STATE))["log_history"]
            ref_t = {h["step"]: h["loss"] for h in st if "loss" in h}
            ref_e = {h["step"]: h["eval_loss"] for h in st if "eval_loss" in h}
            dt = max(abs(v - ref_t[s]) for s, v in r["train_log"] if s in ref_t)
            de = max(abs(v - ref_e[s]) for s, v in r["eval_log"] if s in ref_e)
            r["against_stored_run"] = {"max_abs_diff_train_loss": dt, "max_abs_diff_eval_loss": de,
                                       "stored_eval_loss": ref_e, "stored_best_step": 250}
            print(f"  against their stored run: logged training loss differs by at most {dt:.4f}, "
                  f"validation loss by at most {de:.4f}", flush=True)
        json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
