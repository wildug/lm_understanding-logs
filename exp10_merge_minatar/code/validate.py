"""Validation of Experiment 10's scoring (VALIDATION.md).

1. Experiment 5's evaluator, called through this experiment's code, reproduces Astra's rescored results exactly
   (../../exp5_write_from_scratch/opus55/eval/astra_rescored.json: Breakout 502.88, Asterix 54.413).
2. episode_any (any number of hidden layers) gives exactly Experiment 5's episode result, episode by episode, on
   every two-hidden-layer network tried: both parents in both games, all 1,000 episodes each, and a 2-hidden-layer
   stack with widths 64 (hidden = [64, 64]).
3. A network with 2 hidden layers written as 3 hidden layers with an identity-like middle layer is not exact under
   tanh, so no such test; instead, a 1-hidden-layer and a 3-hidden-layer random network are played by episode_any
   (smoke test: it runs and gives a score).

python validate.py <out.json>
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task, evaluate, edits
from exp5_evaluator import ev5

RESCORED = os.path.join(task.EXP5, "opus55", "eval", "astra_rescored.json")


def per_episode(fn, game, arg):
    with ProcessPoolExecutor(evaluate.WORKERS) as ex:
        return list(ex.map(fn, [(game, arg, i) for i in range(ev5.EPISODES)], chunksize=5))


def main(out_path):
    rec = json.load(open(RESCORED))
    P = task.parents()
    out = {"reproduce": {}, "episode_any_equal": {}}
    nets = {p: {f"{k}{i}": a for i, (W, b) in enumerate(P[p], 1) for k, a in (("W", W), ("b", b))} for p in P}
    stack = edits.apply(open(os.path.join(HERE, "..", "baselines", "edits", "stack_sum.edits")).read(),
                        task.spec("free_shape"))[0]
    nets["stack_sum"] = stack
    for name, W in nets.items():
        for g in task.GAMES:
            r5 = per_episode(ev5.episode, g, W)
            ra = per_episode(evaluate.episode_any, g, task.layers(W))
            eq = r5 == ra
            out["episode_any_equal"][f"{name}/{g}"] = {"equal": eq, "mean": float(np.mean([r[0] for r in r5]))}
            print(name, g, "episode_any equal:", eq, "mean", np.mean([r[0] for r in r5]), flush=True)
            if name in ("A", "B") and g == task.PARENT_GAMES[name]:
                r = ev5.evaluate(g, W, evaluate.WORKERS)
                key = f"networks/{g}/hand.npz"
                out["reproduce"][g] = {"recorded": rec[g][key], "now": r, "identical": r == rec[g][key]}
                print(g, "reproduces astra_rescored.json:", r == rec[g][key], r["mean"], flush=True)
    rng = np.random.default_rng(0)
    for hidden in ([16], [16, 16, 16]):
        dims = [task.N_IN] + hidden + [task.N_OUT]
        W = {}
        for i in range(1, len(dims)):
            W[f"W{i}"] = (rng.standard_normal((dims[i - 1], dims[i])) * 0.3).astype(np.float32)
            W[f"b{i}"] = np.zeros(dims[i], np.float32)
        r = evaluate.play("breakout", W)
        out[f"smoke_{len(hidden)}_hidden"] = r
        print("smoke", hidden, r["evaluator"], r["mean"], flush=True)
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
