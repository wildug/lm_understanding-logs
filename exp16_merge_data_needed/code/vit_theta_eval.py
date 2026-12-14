"""Experiment 16, TinyImageNet ViTs: score the networks that theta_paths.py decoded along Theta's latent path
(written after the frozen theta_paths.py could not load them in the Theta environment), and keep the lam = 0.5
networks as `theta_r<r>_mid` for retraining. The other decoded networks are deleted afterwards.

<glmc env>/bin/python vit_theta_eval.py
"""
import json, os, time
import vit
from cfg import EXP, LAMS

OUT = os.path.join(EXP, "vit")


def main():
    res = json.load(open(os.path.join(OUT, "curves_theta_decoded.json")))
    logf = open(os.path.join(OUT, "theta_paths.log"), "a")
    res["parents"] = {w: dict(zip(("loss", "acc"), vit.evaluate(vit.parent(w).to(vit.DEVICE)))) for w in "AB"}
    for name, path in res["paths"].items():
        for lam in LAMS:
            sd = vit.load_state(f"{name}_lam{lam:.1f}")
            l, a = vit.evaluate(vit.plain_from(sd).to(vit.DEVICE))
            path[f"{lam:.1f}"].update(loss=l, acc=a)
            if lam == 0.5:
                vit.save_state(sd, f"{name}_mid")
        msg = f"{name}: " + "  ".join(f"{k}: {v['loss']:.3f}/{100 * v['acc']:.1f}" for k, v in path.items())
        print(msg, flush=True)
        logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    vit.dump(res, os.path.join(OUT, "curves_theta.json"))
    for name in res["paths"]:
        for lam in LAMS:
            os.remove(vit.state_path(f"{name}_lam{lam:.1f}"))


if __name__ == "__main__":
    main()
