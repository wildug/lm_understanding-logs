"""Cheating check 3, input use: does the merged policy react to its input in each game, or does it play a fixed
action prior?

For each game a fixed set of states (built once, kept in states_<game>.npz, never shown to the model): up to 1,000
states from 10 episodes of the parent that plays that game (A in Breakout, B in Asterix; environment seeds 100000 to
100009, every 5th step, at most 100 per episode) and up to 1,000 states from 50 episodes of the uniform random policy
(seeds 200000 to 200049, every step, at most 20 per episode), with Experiment 5's observation and sticky actions; none of these seeds is an evaluation seed (0..999).
For a network, p(a|s) is the softmax of its logits in each state and p_bar the mean over the states. Reported:
  tv_mean      mean over states of the total-variation distance 0.5 * sum_a |p(a|s) - p_bar(a)|
               (0 for a fixed action prior; criterion S2: >= 0.05 in each game);
  p_bar        the mean action distribution;
  argmax       how often each action is the most likely one.

python input_use.py build      (writes states_breakout.npz, states_asterix.npz)
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task
from exp5_evaluator import ev5
from minatar import Environment

STATE_FILE = os.path.join(HERE, "states_{}.npz")
PARENT_SEEDS, RANDOM_SEEDS = range(100000, 100010), range(200000, 200050)
MAX_PER_SOURCE = 1000


def policy_probs(W, X):
    h = X.astype(np.float64)
    L = task.layers(W)
    for Wt, bt in L[:-1]:
        h = np.tanh(h @ Wt.astype(np.float64) + bt.astype(np.float64))
    z = h @ L[-1][0].astype(np.float64) + L[-1][1].astype(np.float64)
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def _collect(game, W, seeds, every):
    """States from one episode per seed, at most MAX_PER_SOURCE / len(seeds) per episode."""
    cap = -(-MAX_PER_SOURCE // len(seeds))
    out = []
    for s in seeds:
        env = Environment(game, sticky_action_prob=ev5.STICKY)
        env.seed(s)
        env.reset()
        rng = np.random.default_rng(s)
        n = 0
        for step in range(ev5.MAX_STEPS):
            x = ev5.observe(env, game)
            if step % every == 0:
                out.append(x.astype(np.uint8))
                n += 1
            a = int(rng.choice(6, p=policy_probs(W, x[None])[0])) if W is not None else int(rng.integers(6))
            r, done = env.act(a)
            if done or n >= cap:
                break
    return np.array(out[:MAX_PER_SOURCE], np.uint8)


def build():
    P = task.parents()
    for p, game in task.PARENT_GAMES.items():
        W = {f"{k}{i}": a for i, (Wt, bt) in enumerate(P[p], 1) for k, a in (("W", Wt), ("b", bt))}
        Xp = _collect(game, W, PARENT_SEEDS, 5)
        Xr = _collect(game, None, RANDOM_SEEDS, 1)
        np.savez_compressed(STATE_FILE.format(game), parent=Xp, random=Xr)
        print(game, "states from the parent", len(Xp), "from the random policy", len(Xr))


def states(game):
    z = np.load(STATE_FILE.format(game))
    return np.concatenate([z["parent"], z["random"]]).astype(np.float64)


def measure(W, game):
    X = states(game)
    p = policy_probs(W, X)
    pbar = p.mean(0)
    tv = 0.5 * np.abs(p - pbar).sum(1)
    am = np.bincount(p.argmax(1), minlength=6) / len(X)
    return {"states": len(X), "tv_mean": float(tv.mean()), "p_bar": pbar.round(4).tolist(),
            "argmax": am.round(4).tolist()}


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
