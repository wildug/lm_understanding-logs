"""Experiment 15, diffusion part: data, loss and training for the circle / square DDPMs (MLP 160 -> 64 -> 64 -> 144).

Data. The parents' training images are not part of the release, and the classifier's shape generator does not follow
their distribution. The data here are therefore the parents' own samples: images drawn from the circle model A and
from the square model B with Experiment 9's sampler (seeds 10,000+ for training, 20,000+ for the held-out set; the
evaluation of generated samples uses seed 424,242), keeping those that Experiment 9's classifier assigns to the
parent's shape: 20,000 training and 5,000 held-out images per shape.

Loss. The parents' training loss: for an image x0, a step t (uniform in 0..999) and Gaussian noise eps, the mean
squared error of the network's prediction of x0 from x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps. On the held-out
set it is computed with 4 fixed draws of (t, eps) per image (seed 7), the same for every network; `joint` is the
mean of the circle loss and the square loss.

Training (the parents': "Adam, 40,000 steps, batch 512"; the learning rate is not recorded): Adam, learning rate
1e-3, batch 512 (256 circles and 256 squares for joint training), PyTorch's default initialization for `scratch`.
"""
import os, sys
import numpy as np
from paths import CACHE, E9

sys.path.append(os.path.join(E9, "code"))
import ddpm                       # noqa: E402  (Experiment 9's sampler and schedule)

NAMES = ("W1", "b1", "W2", "b2", "W3", "b3")
N_TRAIN, N_HELD = 20_000, 5_000
DATA = os.path.join(CACHE, "ddpm_data.npz")
LR, BATCH = 1e-3, 512


def load_net(path):
    z = np.load(path)
    return {k: z[k].astype(np.float32) for k in NAMES}


def save_net(W, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **{k: np.asarray(W[k], np.float32) for k in NAMES})


def layers(W):
    return [(W[f"W{i}"].astype(np.float64), W[f"b{i}"].astype(np.float64)) for i in (1, 2, 3)]


def parents():
    import task
    P = task.parents()
    return {p: {f"{k}{i}": a.astype(np.float32) for i, (Wt, bt) in enumerate(P[p], 1) for k, a in (("W", Wt), ("b", bt))}
            for p in "AB"}


def _draw(args):
    p, seed = args
    import task, classifier
    X = ddpm.sample(task.parents()[p], 1000, seed=seed)
    return X[classifier.classify(X)["label"] == {"A": 0, "B": 1}[p]].astype(np.float32)


def build_data(procs=12):
    from multiprocessing import Pool
    out, info = {}, {}
    with Pool(procs) as pool:
        for split, n, base in (("train", N_TRAIN, 10_000), ("held", N_HELD, 20_000)):
            for p, shape in (("A", "circle"), ("B", "square")):
                k = int(n / 1000 * 1.05) + 2                 # about 1 % of the samples are not the parent's shape
                X = np.concatenate(pool.map(_draw, [(p, base + (0 if p == "A" else 5_000) + i) for i in range(k)]))
                assert len(X) >= n, (split, shape, len(X))
                out[f"{split}_{shape}"] = X[:n]
                info[f"{split}_{shape}"] = {"drawn": k * 1000, "kept_share": float(len(X) / (k * 1000)), "used": n,
                                            "mean_pixel": float(X[:n].mean())}
    os.makedirs(CACHE, exist_ok=True)
    np.savez(DATA, **out)
    return info


def data():
    z = np.load(DATA)
    return {k: z[k] for k in z.files}


_noise = {}


def loss(W, X, reps=4, seed=7):
    """Mean squared error of the predicted clean image over the images X, with fixed (t, eps) draws."""
    key = (len(X), reps, seed)
    if key not in _noise:
        rng = np.random.default_rng(seed)
        _noise[key] = [(rng.integers(0, ddpm.T, len(X)), rng.standard_normal(X.shape)) for _ in range(reps)]
    L, tot = layers(W), 0.0
    for t, eps in _noise[key]:
        ab = ddpm.ABAR[t][:, None]
        h = np.concatenate([np.sqrt(ab) * X + np.sqrt(1 - ab) * eps,
                            np.sin(t[:, None] * ddpm.FREQ), np.cos(t[:, None] * ddpm.FREQ)], axis=1)
        for Wt, bt in L[:-1]:
            h = np.maximum(h @ Wt + bt, 0.0)
        tot += float(((h @ L[-1][0] + L[-1][1] - X) ** 2).mean())
    return tot / reps


def losses(W, D=None):
    D = D or data()
    c, s = loss(W, D["held_circle"]), loss(W, D["held_square"])
    return {"circle": c, "square": s, "joint": 0.5 * (c + s)}


def train(W0, steps, seed, checkpoints, shapes=("circle", "square"), D=None):
    """Adam on the denoising loss from W0 (None: a fresh network). Returns {step: weights} for the checkpoints."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    D = D or data()
    X = [torch.from_numpy(D[f"train_{s}"]) for s in shapes]
    net = torch.nn.Sequential(torch.nn.Linear(160, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, 144))
    if W0 is not None:
        with torch.no_grad():
            for i, lin in zip((1, 2, 3), (net[0], net[2], net[4])):
                lin.weight.copy_(torch.from_numpy(np.asarray(W0[f"W{i}"], np.float32).T))
                lin.bias.copy_(torch.from_numpy(np.asarray(W0[f"b{i}"], np.float32)))
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(100_000 + seed)
    abar = torch.from_numpy(ddpm.ABAR).float()
    freq = torch.from_numpy(ddpm.FREQ).float()
    out = {}

    def snap():
        return {f"{k}{i}": (lin.weight.detach().numpy().T.copy() if k == "W" else lin.bias.detach().numpy().copy())
                for i, lin in zip((1, 2, 3), (net[0], net[2], net[4])) for k in ("W", "b")}
    for step in range(steps + 1):
        if step in checkpoints:
            out[step] = snap()
        if step == steps:
            break
        x0 = torch.cat([x[torch.randint(len(x), (BATCH // len(X),), generator=gen)] for x in X])
        t = torch.randint(ddpm.T, (len(x0),), generator=gen)
        eps = torch.randn(x0.shape, generator=gen)
        ab = abar[t][:, None]
        tf = t[:, None].float()
        inp = torch.cat([ab.sqrt() * x0 + (1 - ab).sqrt() * eps, torch.sin(tf * freq), torch.cos(tf * freq)], dim=1)
        l = ((net(inp) - x0) ** 2).mean()
        opt.zero_grad()
        l.backward()
        opt.step()
    return out
