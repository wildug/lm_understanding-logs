"""Generate every network of this experiment (theta_merge.py). Refuses to run unless FROZEN.md verifies.

python run_theta.py lape     computes Theta's per-tensor conditioning vectors for this experiment's shapes (lape.py)
python run_theta.py          the padded parents, the weight-space controls, Theta's round trips and latent merges

conda env `theta` (wsl-theta 1.0.1), one GPU.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.join(os.path.dirname(os.path.dirname(HERE)), "exp12_theta_merge_diffusion", "code")
sys.path[:0] = [HERE] + ([SHARED] if SHARED != HERE else [])
import theta_merge, lape, freeze   # before config: the earlier experiment's code folder, which config puts on
import config                      # sys.path, has modules of the same names (freeze.py, score.py)


def lape_specs():
    out = []
    for H in config.WIDTHS:
        out += [f"0.weight:{H}x{config.N_IN}", f"0.bias:{H}", f"2.weight:{H}x{H}", f"2.bias:{H}",
                f"4.weight:{config.N_OUT}x{H}", f"4.bias:{config.N_OUT}"]
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["lape"]:
        os.makedirs(os.path.dirname(config.LAPE), exist_ok=True)
        lape.build(config.LAPE, lape_specs())
    else:
        if not freeze.verify(config):
            sys.exit("FROZEN.md does not verify: nothing was run")
        theta_merge.run(config.EXP, config.parents(), config.WIDTHS, config.LAPE, config.perms())
