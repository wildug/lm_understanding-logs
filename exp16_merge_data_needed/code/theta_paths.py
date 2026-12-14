"""Experiment 16, Theta side: the path between two parents in Theta-3B's latent space.

For r in (0, 100) refinement steps: decode(lam * z_A + (1 - lam) * z_B), lam = 0, 0.1, ..., 1, token by token, as
`lat_lerp_r<r>` of Experiment 15. Every decoded network is scored; the lam = 0.5 networks are saved for retraining.
The latents come from theta_latents.py; those of the TinyShakespeare parent shk0 from Experiment 15's cache (stored
there in float16; the decoded network is compared with the one Experiment 15 decoded from float32).

<theta env>/bin/python theta_paths.py cross | vit

For `vit` the decoded networks are only written out here (the Theta environment's transformers names the ViT's
weights differently and cannot load them); vit_theta_eval.py scores them in the other environment. This split was
made after the frozen version failed at its first evaluation; what is decoded and how is unchanged.
"""
import os, sys, time
import torch
from cfg import CACHE, CACHE15, E15, EXP, LAMS, LM_SETTINGS

sys.path.insert(0, os.path.join(E15, "code"))
import theta_big as tb                      # noqa: E402
from theta_latents import lape_path, latent_path, parent_sd

LEVELS = (0, 100)


def latents(name, r):
    if name in ("shk0", "shk1"):            # Experiment 15: A = seed 0, B = seed 1
        return torch.load(os.path.join(CACHE15, "gpt2_latents", f"{'A' if name == 'shk0' else 'B'}_r{r}.pt")).float()
    return torch.load(latent_path(name, r)).float()


def main():
    setting = sys.argv[1]
    is_vit = setting == "vit"
    if is_vit:
        import vit
        a, b = "vitA", "vitB"
        out_dir = os.path.join(EXP, "vit")
        score = lambda sd: {}                      # scored by vit_theta_eval.py
        save = lambda sd, name: vit.save_state(sd, name)
        show = lambda p: "(scored later)"
    else:
        import lm
        a, b = LM_SETTINGS[setting]["A"], LM_SETTINGS[setting]["B"]
        out_dir = os.path.join(EXP, "lm", setting)
        score = lambda sd: lm.losses(lm.model_from(sd), setting)
        save = lambda sd, name: lm.save_state(sd, setting, name)
        show = lambda p: "/".join(f"{p['test'][d]:.3f}" for d in LM_SETTINGS[setting]["data"])
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "theta_paths.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        logf.flush()
    sa, sb = parent_sd(a), parent_sd(b)
    th = tb.ThetaBig(lape_path(a))
    res = {"setting": setting, "A": a, "B": b, "lams": LAMS, "convention": "lam = weight of A", "paths": {},
           "parents": {"A": score(sa), "B": score(sb)}, "latents": {}, "round_trip_error": {}}
    log(f"{setting}: A = {a}, B = {b}; parents {show(res['parents']['A'])} and {show(res['parents']['B'])}")
    for r in LEVELS:
        za, zb = latents(a, r), latents(b, r)
        res["latents"][f"r{r}"] = {"rms_z_A": float(za.pow(2).mean().sqrt()), "rms_z_B": float(zb.pow(2).mean().sqrt()),
                                   "cosine_z_A_z_B": float((za * zb).sum() / (za.norm() * zb.norm()))}
        path = {}
        for lam in LAMS:
            sd = th.decode(lam * za + (1 - lam) * zb, sa)
            ref = {k: lam * sa[k].float() + (1 - lam) * sb[k].float() for k in sa if torch.is_floating_point(sa[k])}
            path[f"{lam:.1f}"] = {**score(sd), "rel_sq_error_vs_weight_lerp": tb.rel_error(sd, ref)}
            if is_vit:
                save(sd, f"theta_r{r}_lam{lam:.1f}")
            elif lam == 0.5:
                save(sd, f"theta_r{r}_mid")
            if lam == 1.0:
                res["round_trip_error"][f"A_r{r}"] = tb.rel_error(sd, {k: v for k, v in sa.items() if torch.is_floating_point(v)})
                if a == "shk0" and r == 100:        # the same network was decoded from float32 latents in Experiment 15
                    from safetensors.torch import load_file
                    old = load_file(os.path.join(CACHE15, "gpt2_states", "rt_A_r100.safetensors"))
                    res["float16_latents_check"] = max(float((sd[k] - old[k]).abs().max()) for k in old)
                    log(f"  shk0 decoded from float16 latents: at most {res['float16_latents_check']:.2g} from "
                        f"Experiment 15's network (float32 latents)")
            if lam == 0.0:
                res["round_trip_error"][f"B_r{r}"] = tb.rel_error(sd, {k: v for k, v in sb.items() if torch.is_floating_point(v)})
        res["paths"][f"theta_r{r}"] = path
        log(f"theta_r{r}: " + "  ".join(f"{k}: {show(v)}" for k, v in path.items()))
        log(f"  round-trip error A {res['round_trip_error'][f'A_r{r}']:.4g}, B {res['round_trip_error'][f'B_r{r}']:.4g}; "
            f"latents {res['latents'][f'r{r}']}")
        (vit.dump if is_vit else lm.dump)(res, os.path.join(out_dir, "curves_theta_decoded.json" if is_vit else "curves_theta.json"))


if __name__ == "__main__":
    main()
