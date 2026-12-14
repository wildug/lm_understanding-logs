"""Experiment 15, GPT-2 part, weight-space side: the three interpolation paths of Theus et al. (2025) between the
two TinyShakespeare parents, recomputed with their code and their trained merger, and the midpoints for retraining.

  vanilla           lam * A + (1 - lam) * B on the stored weights
  weight_matching   their merger before training: B aligned to A by their data-free weight matching
  learned_matching  their merger after training (the stored checkpoint of the run merge_seed_0_1_baseline)
lam = 1 is A (model_dir_0, seed 0), lam = 0 is B (seed 1), as in their eval.py. The losses are compared with the
numbers stored in their repository. Their merger computes the interpolated weights inside the forward pass; for
retraining the lam = 0.5 network is written out as an ordinary GPT-2 (`materialize`) and checked against the merger.
Their method reparametrizes the models first (LayerNorm scales absorbed, LayerNorm replaced by RMSNorm with the mean
subtraction folded into the weights), so these two midpoints are GPT-2s with RMSNorm; the function is the same.

<glmc env>/bin/python gpt2_weight_paths.py
"""
import copy, json, os, sys
import torch
from torch import nn
from safetensors.torch import load_file
from transformers import GPT2LMHeadModel, set_seed
from transformers.pytorch_utils import Conv1D
import gpt2_common as g
from paths import EXP, GLMC, GPT2_A, GPT2_B, GPT2_MERGER, GPT2_MERGER_META, GPT2_STORED_CURVES, GPT2_STORED_SAMPLER

sys.path.insert(0, GLMC)
import merger as glmc_merger            # noqa: E402  (Theus et al.'s code, read only)
import utils as glmc_utils              # noqa: E402

LAMS = [round(0.1 * i, 1) for i in range(11)]
OUT = os.path.join(EXP, "gpt2", "curves_weights.json")


def build_merger():
    """As in their eval.py main(): seed 42, the two parents, their token frequencies, the full method."""
    meta = json.load(open(GPT2_MERGER_META))
    assert not meta.get("permutations_only") and not meta.get("residual_only")
    set_seed(42)
    vanilla = GPT2LMHeadModel.from_pretrained(GPT2_A)          # eval.py builds this one first; kept for the RNG order
    base0, base1 = GPT2LMHeadModel.from_pretrained(GPT2_A).eval(), GPT2LMHeadModel.from_pretrained(GPT2_B).eval()
    for m in (base0, base1):
        m.config.attn_implementation = "eager"
        m._attn_implementation = "eager"
    freqs = torch.load(os.path.join(GLMC, meta["token_freqs_path"]), map_location="cpu")
    mm = glmc_merger.GPTMerger(base0, base1, token_freqs=freqs, permutations_only=False)
    del vanilla
    return glmc_merger.GPTMergerWrapper(config=base0.config, merger_model=mm).to(g.DEVICE).eval()


def at(wrapper, lam):
    wrapper.merger_model.set_sampler(sampler_type=None, fixed_coeff=float(lam))
    return wrapper


def empty_reparametrized(config):
    """A GPT-2 in the parametrization of their merger: RMSNorm in place of LayerNorm, and attention written as
    full circuits (their project_to_attn_circuits: every head has embed_dim + 1 dimensions, so c_attn maps
    256 -> 3 * 4 * 257 and c_proj 4 * 257 -> 256). 35.3M parameters instead of 30.5M; same family of functions."""
    m = GPT2LMHeadModel(config)
    m.config.attn_implementation = "eager"
    m._attn_implementation = "eager"
    glmc_utils.replace_layernorm(m)
    for blk in m.transformer.h:
        a = blk.attn
        a.head_dim = a.embed_dim + 1
        a.split_size = a.num_heads * a.head_dim
        a.c_attn = Conv1D(3 * a.split_size, a.embed_dim)
        a.c_proj = Conv1D(a.embed_dim, a.split_size)
    return m


def rebuild(sd):
    """A materialized network from its state dict."""
    m = empty_reparametrized(g.config())
    m.load_state_dict(sd, strict=True)
    return m.to(g.DEVICE)


@torch.no_grad()
def materialize(wrapper, lam):
    """The merger's network at lam as an ordinary GPT2LMHeadModel (RMSNorm in place of LayerNorm): every sub-module's
    interpolated weight, computed as the sub-module's forward pass computes it."""
    mm = wrapper.merger_model
    mm._project(coeff=float(lam))
    ip = glmc_utils.interpolate
    src = mm.model
    out = empty_reparametrized(src.config).to(g.DEVICE)

    def emb(dst, m):
        dst.weight.copy_(ip(m.embedding_0.weight, m.embedding_1.weight @ m.P, m.coeff))

    def rms(dst, m):
        dst.weight.fill_(1.0)
        dst.bias.copy_(ip(m.bias_0, m.P @ m.bias_1, m.coeff))

    def conv(dst, w, b):
        dst.weight.copy_(w)
        dst.bias.copy_(b.reshape(-1))

    emb(out.transformer.wte, src.transformer.wte)
    emb(out.transformer.wpe, src.transformer.wpe)
    for d, s in zip(out.transformer.h, src.transformer.h):
        rms(d.ln_1, s.ln_1)
        rms(d.ln_2, s.ln_2)
        m = s.attn.c_attn
        w1, b1 = m._permute_heads(m.conv1d_1_weight, m.conv1d_1_bias, m.P_out)
        conv(d.attn.c_attn, ip(m.conv1d_0_weight, w1, m.coeff), ip(m.conv1d_0_bias, b1, m.coeff))
        m = s.attn.c_proj
        w1, b1 = m._permute_heads(m.conv1d_1_weight @ m.P_out, m.conv1d_1_bias @ m.P_out, m.P_in)
        conv(d.attn.c_proj, ip(m.conv1d_0_weight, w1, m.coeff), ip(m.conv1d_0_bias, b1, m.coeff))
        for name in ("c_fc", "c_proj"):
            m = getattr(s.mlp, name)
            w1 = m.conv1d_1_weight
            if m.P_in is not None:
                w1 = m.P_in @ w1
            if m.P_out is not None:
                w1 = w1 @ m.P_out
            b1 = m.conv1d_1_bias if m.P_out is None else m.conv1d_1_bias @ m.P_out
            conv(getattr(d.mlp, name), ip(m.conv1d_0_weight, w1, m.coeff), ip(m.conv1d_0_bias, b1, m.coeff))
    rms(out.transformer.ln_f, src.transformer.ln_f)
    m = src.lm_head
    out.lm_head.weight.copy_(ip(m.conv1d_0_weight, m.P_in @ m.conv1d_1_weight, m.coeff).t())
    return out.eval()


@torch.no_grad()
def check(wrapper, lam, model):
    x = g.blocks("test")[:8].to(g.DEVICE)
    return float((at(wrapper, lam)(input_ids=x).logits - model(input_ids=x).logits).abs().max())


def main():
    stored = json.load(open(GPT2_STORED_CURVES))
    sampler = json.load(open(GPT2_STORED_SAMPLER))
    sa, sb = g.parent_state("A"), g.parent_state("B")
    res = {"lams": LAMS, "convention": "lam = weight of A (model_dir_0, seed 0); lam = 0 is B (seed 1)", "paths": {},
           "stored_in_their_repository": {k: stored[f"coeff_losses_{k}"] for k in
                                          ("vanilla", "weight_matching", "learned_matching")},
           "materialized": {}}

    def sweep(name, fn):
        res["paths"][name] = {}
        for lam in LAMS:
            m = fn(lam)
            res["paths"][name][f"{lam:.1f}"] = {"test": g.loss_of(m, "test"), "validation": g.loss_of(m, "validation")}
        key = {"vanilla": "vanilla", "weight_matching": "weight_matching", "learned_matching": "learned_matching"}[name]
        diff = max(abs(res["paths"][name][f"{lam:.1f}"]["test"] - stored[f"coeff_losses_{key}"][f"{lam:.6f}"])
                   for lam in LAMS)
        res["paths"][name]["max_abs_difference_to_stored_test_loss"] = diff
        print(name, {k: round(v["test"], 4) for k, v in res["paths"][name].items() if isinstance(v, dict)},
              "| max difference to their stored curve", f"{diff:.2g}", flush=True)

    sweep("vanilla", lambda lam: g.model_from(g.lerp_state(sa, sb, lam)))
    g.save_state(g.lerp_state(sa, sb, 0.5), "vanilla_mid")
    wrapper = build_merger()

    def keep(name):
        m = materialize(wrapper, 0.5)
        res["materialized"][name] = {
            "max_abs_logit_difference_to_merger": check(wrapper, 0.5, m),
            "test": g.loss_of(m, "test"), "validation": g.loss_of(m, "validation"), "architecture": "gpt2 with RMSNorm"}
        g.save_state(m.state_dict(), name)
        res["materialized"][name]["parameters"] = sum(p.numel() for p in m.parameters())
        res["materialized"][name]["test_after_reload"] = g.loss_of(rebuild(g.load_state(name)).eval(), "test")
        for end, lam in (("A_end", 1.0), ("B_end", 0.0)):       # the path's own endpoints, as ordinary networks
            e = materialize(wrapper, lam)
            res["materialized"][f"{name}_{end}"] = {"max_abs_logit_difference_to_merger": check(wrapper, lam, e),
                                                    "test": g.loss_of(e, "test")}
        print(name, res["materialized"][name], flush=True)

    sweep("weight_matching", lambda lam: at(wrapper, lam))
    keep("weight_matching_mid")
    missing, unexpected = wrapper.load_state_dict(load_file(GPT2_MERGER), strict=False)
    res["merger_checkpoint"] = {"missing_keys": len(missing), "unexpected_keys": len(unexpected),
                                "stored_sampler_test_loss_at_0.5": sampler["coeff_losses"]["0.500000"]}
    sweep("learned_matching", lambda lam: at(wrapper, lam))
    keep("learned_matching_mid")
    g.dump(res, OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
