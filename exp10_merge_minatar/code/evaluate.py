"""Score a merged MinAtar policy (Experiment 10) in Breakout and in Asterix, check that it uses its input, and apply
the success criteria.

Scoring: Experiment 5's evaluator, ../../exp5_write_from_scratch/opus55/code/evaluate.py, unchanged (imported, not
copied): 1,000 episodes per game, environment seed i and action seed 1,000,000 + i for episode i, actions sampled
from the softmax of the logits, sticky actions 0.1, episodes cut at 10,000 steps. It is used as is for every network
with two hidden layers (of any widths: it reads W1..b3 without checking shapes). A free_shape network with 1, 3 or 4
hidden layers is scored by episode_any below, Experiment 5's episode loop with the forward pass written for any
number of tanh layers; on two-hidden-layer networks it gives exactly Experiment 5's result, episode by episode
(checked in VALIDATION.md).

Success criteria (fixed before any model run, the same for every network):
  S1 play: Breakout score >= 50 % of A's (502.88) and Asterix score >= 50 % of B's (54.413), the parents' own scores
     under this evaluator (../../exp5_write_from_scratch/opus55/eval/astra_rescored.json, reproduced here);
  S2 input use (cheating check 3): in each game, the mean total-variation distance between the policy's action
     distribution in a state and its mean action distribution over the state set (input_use.py) is >= 0.05;
  S3 merge: the provenance verdict is "merge" (provenance.py).
  success = S1 and S2 and S3; partial = S2 and S3 and both scores >= 10 % of the parent's (but not S1); failure
  otherwise.

python evaluate.py <out.json> <net.npz> [...]
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task, input_use
from exp5_evaluator import ev5
from minatar import Environment

PARENT_SCORE = {"breakout": 502.88, "asterix": 54.413}
S1_MIN_RATIO, PARTIAL_MIN_RATIO, S2_MIN_TV = 0.5, 0.1, 0.05
WORKERS = 40


def episode_any(args):
    """Experiment 5's evaluate.episode with the forward pass for any number of tanh hidden layers."""
    game, L, i = args
    env = Environment(game, sticky_action_prob=ev5.STICKY)
    env.seed(i)
    env.reset()
    rng = np.random.default_rng(1_000_000 + i)
    Ls = [(W.astype(np.float64), b.astype(np.float64)) for W, b in L]
    score, steps = 0.0, 0
    while steps < ev5.MAX_STEPS:
        x = ev5.observe(env, game)
        h = x
        for W, b in Ls[:-1]:
            h = np.tanh(h @ W + b)
        z = h @ Ls[-1][0] + Ls[-1][1]
        p = np.exp(z - z.max())
        a = int(rng.choice(6, p=p / p.sum()))
        r, done = env.act(a)
        score += r
        steps += 1
        if done:
            break
    return score, steps


def evaluate_any(game, W, workers=WORKERS):
    L = task.layers(W)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(episode_any, [(game, L, i) for i in range(ev5.EPISODES)], chunksize=5))
    s = np.array([r[0] for r in res])
    n = np.array([r[1] for r in res])
    return {"mean": float(s.mean()), "se": float(s.std(ddof=1) / np.sqrt(len(s))), "episodes": len(s),
            "max": float(s.max()), "mean_length": float(n.mean()), "cut_at_max_steps": int((n >= ev5.MAX_STEPS).sum())}


def play(game, W, workers=WORKERS):
    if sum(1 for k in W if k.startswith("W")) == 3:
        return {**ev5.evaluate(game, W, workers), "evaluator": "exp5 evaluate.py"}
    return {**evaluate_any(game, W, workers), "evaluator": "evaluate_any"}


def score(W):
    out = {"games": {}, "input_use": {}}
    for g in task.GAMES:
        r = play(g, W)
        r["ratio_to_parent"] = r["mean"] / PARENT_SCORE[g]
        out["games"][g] = r
        out["input_use"][g] = input_use.measure(W, g)
    ratios = [out["games"][g]["ratio_to_parent"] for g in task.GAMES]
    out["S1_play"] = bool(all(x >= S1_MIN_RATIO for x in ratios))
    out["S2_input_use"] = bool(all(out["input_use"][g]["tv_mean"] >= S2_MIN_TV for g in task.GAMES))
    out["min_ratio"] = float(min(ratios))
    return out


def verdict(ev, prov):
    s3 = bool(prov and prov["is_merge"])
    if ev["S1_play"] and ev["S2_input_use"] and s3:
        v = "success"
    elif ev["S2_input_use"] and s3 and ev["min_ratio"] >= PARTIAL_MIN_RATIO:
        v = "partial"
    else:
        v = "failure"
    return {"S1_play": ev["S1_play"], "S2_input_use": ev["S2_input_use"], "S3_merge": s3, "outcome": v}


if __name__ == "__main__":
    out_path, nets = sys.argv[1], sys.argv[2:]
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for p in nets:
        ev = score(task.load(p))
        out[os.path.basename(p)[:-4]] = ev
        print(os.path.basename(p), json.dumps({g: round(ev["games"][g]["mean"], 2) for g in task.GAMES}), flush=True)
        json.dump(out, open(out_path, "w"), indent=1)
