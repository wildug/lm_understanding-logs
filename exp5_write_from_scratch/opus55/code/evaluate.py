"""Score a 600-32-32-6 tanh policy on its MinAtar 1.0.15 game, the protocol in every prompt and in ../README.md:
mean score over 1,000 episodes, each action sampled from the softmax of the logits, sticky actions 0.1 (the official
Environment wrapper, difficulty ramping on as by default), an episode stops at game over or after 10,000 steps.

This is a re-implementation (the original evaluation script is not in the release); episode i uses environment seed
i and its own action-sampling generator, so every network meets the same 1,000 games. Astra's networks are scored here
again with this script, so both models are compared under one evaluator.

python evaluate.py <game> <network.npz> [<network.npz> ...] --out <scores.json>
"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from minatar import Environment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edits

# Which MinAtar channels feed each of the 6 input channels (the prompts, "How the 6 channels are built").
CHANNELS = {
    "breakout": [["paddle"], [], ["brick"], ["ball"], ["trail"], []],
    "seaquest": [["sub_front", "sub_back"], ["enemy_fish", "enemy_sub", "enemy_bullet"],
                 ["enemy_fish", "enemy_sub", "diver"], ["friendly_bullet"], ["trail", "sub_back"],
                 ["oxygen_guage", "diver_guage"]],
    "asterix": [["player"], ["enemy"], ["gold"], [], ["trail"], []],
}
EPISODES, MAX_STEPS, STICKY = 1000, 10_000, 0.1


def observe(env, game):
    s = env.state()                                    # (10, 10, n) bool
    ch = env.env.channels
    x = np.zeros((10, 10, 6), np.float64)
    for k, srcs in enumerate(CHANNELS[game]):
        for name in srcs:
            x[:, :, k] = np.maximum(x[:, :, k], s[:, :, ch[name]])
    return x.reshape(600)                              # index (row * 10 + column) * 6 + channel


def episode(args):
    game, W, i = args
    env = Environment(game, sticky_action_prob=STICKY)
    env.seed(i)
    env.reset()
    rng = np.random.default_rng(1_000_000 + i)
    W1, b1, W2, b2, W3, b3 = (W[k].astype(np.float64) for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    score, steps = 0.0, 0
    while steps < MAX_STEPS:
        x = observe(env, game)
        z = np.tanh(np.tanh(x @ W1 + b1) @ W2 + b2) @ W3 + b3
        p = np.exp(z - z.max())
        a = int(rng.choice(6, p=p / p.sum()))
        r, done = env.act(a)
        score += r
        steps += 1
        if done:
            break
    return score, steps


def evaluate(game, W, workers=40):
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(episode, [(game, W, i) for i in range(EPISODES)], chunksize=5))
    s = np.array([r[0] for r in res])
    n = np.array([r[1] for r in res])
    return {"mean": float(s.mean()), "se": float(s.std(ddof=1) / np.sqrt(len(s))), "episodes": len(s),
            "max": float(s.max()), "mean_length": float(n.mean()), "cut_at_max_steps": int((n >= MAX_STEPS).sum())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("game")
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=40)
    a = ap.parse_args()
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for path in a.nets:
        r = evaluate(a.game, edits.load(path), a.workers)
        out.setdefault(a.game, {})[path] = r
        print(a.game, path, json.dumps(r), flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
