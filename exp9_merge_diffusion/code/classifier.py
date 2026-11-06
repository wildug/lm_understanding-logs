"""Shape classifier for 12 x 12 samples: circle, square, triangle, or invalid.

Experiment 2's own classifier is not released (../../exp2_diffusion/eval/answer_key.json records only its results:
a 3-way classifier, no "invalid" class). This one has two parts:

1. A small CNN (3 x conv 3x3 + 2 dense layers) trained only on synthetic shapes (shapes.random_batch: circles,
   squares, triangles of broad sizes, positions, edge softness, brightness and noise). Its argmax is the
   "forced-choice" label, the like-for-like comparison with Experiment 2's recorded classifier results.
2. An explicit invalid rule. A sample is invalid, with the first reason that applies, if
     (a) empty:   fewer than 3 pixels are above 0 (no shape);
     (b) several: the pixels above 0 form more than one 8-connected component (several shapes or fragments);
     (c) unlike:  its root-mean-square distance to the nearest clean template of the CNN's class
                  (shapes.template_bank) is above that class's threshold tau.
   tau is calibrated once, on parent samples generated with the calibration seed (never the evaluation seed): for
   each class, the 99.5th percentile of that distance over the samples of the class's own parent model (the circle,
   square and triangle models of Experiment 2) that pass (a) and (b) and that the CNN gives that class. So a valid
   circle is one the CNN calls a circle and that is as close to an ideal disc as 99.5 % of the circle model's own
   circles; a blend of a circle and a square, a rectangle, an ellipse or a smudge is invalid.
Otherwise the label is the CNN's class.

python classifier.py train        # trains the CNN -> classifier_cnn.pt, then calibrates tau -> classifier_tau.json
python classifier.py calibrate    # recalibrates tau only
"""
import json, os, sys, time
import numpy as np
import torch
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shapes, ddpm

CNN_FILE = os.path.join(HERE, "classifier_cnn.pt")
TAU_FILE = os.path.join(HERE, "classifier_tau.json")
TRAIN_SEED, BANK_SEED, CALIB_SEED = 101, 202, 12345     # CALIB_SEED: parent samples used to set tau (not eval seed)
CALIB_N, TAU_PERCENTILE = 2000, 99.5
EXP2 = os.path.join(HERE, "..", "..", "exp2_diffusion", "networks")
PARENTS = {"circle": "d88aba69", "square": "a6a9dfb7", "triangle": "246a5b58"}
LABELS = ("circle", "square", "triangle", "invalid")


class CNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        c = torch.nn.Conv2d
        self.f = torch.nn.Sequential(c(1, 16, 3, padding=1), torch.nn.ReLU(), c(16, 32, 3, padding=1), torch.nn.ReLU(),
                                     torch.nn.MaxPool2d(2), c(32, 64, 3, padding=1), torch.nn.ReLU(),
                                     torch.nn.MaxPool2d(2), torch.nn.Flatten(), torch.nn.Linear(576, 128),
                                     torch.nn.ReLU(), torch.nn.Linear(128, 3))

    def forward(self, x):
        return self.f(x.view(-1, 1, 12, 12))


def train(n_per_class=60_000, epochs=8):
    torch.manual_seed(TRAIN_SEED)
    rng = np.random.default_rng(TRAIN_SEED)
    X, y = shapes.random_batch(n_per_class, rng)
    Xv, yv = shapes.random_batch(3000, rng)
    X, y, Xv, yv = map(torch.from_numpy, (X, y, Xv, yv))
    net = CNN()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(X) // 512))
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        net.train()
        for i in range(0, len(X) - 511, 512):
            idx = perm[i:i + 512]
            loss = torch.nn.functional.cross_entropy(net(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            acc = (net(Xv).argmax(1) == yv).float().mean().item()
        print(f"epoch {ep + 1}: loss {loss.item():.4f}, synthetic validation accuracy {acc:.4f}", flush=True)
    torch.save(net.state_dict(), CNN_FILE)
    return acc


_cache = {}


def _net():
    if "net" not in _cache:
        net = CNN()
        net.load_state_dict(torch.load(CNN_FILE))
        net.eval()
        _cache["net"] = net
    return _cache["net"]


def _bank():
    if "bank" not in _cache:
        T, lab = shapes.template_bank(np.random.default_rng(BANK_SEED))
        _cache["bank"] = (T.astype(np.float64), lab, (T.astype(np.float64) ** 2).sum(1))
    return _cache["bank"]


def cnn_probs(X):
    with torch.no_grad():
        return torch.softmax(_net()(torch.from_numpy(np.asarray(X, np.float32))), 1).numpy()


def template_distance(X):
    """RMS distance of each sample to the nearest template of each class: n x 3."""
    T, lab, tn = _bank()
    X = np.asarray(X, np.float64)
    out = np.zeros((len(X), 3))
    for i in range(0, len(X), 500):
        xb = X[i:i + 500]
        d2 = (xb ** 2).sum(1)[:, None] - 2 * xb @ T.T + tn[None, :]
        for k in range(3):
            out[i:i + 500, k] = np.sqrt(np.maximum(d2[:, lab == k].min(1), 0) / 144)
    return out


def geometry(X):
    """Per sample: pixels above 0, number of 8-connected components of them."""
    B = np.asarray(X).reshape(-1, 12, 12) > 0
    n_on = B.sum((1, 2))
    ncomp = np.array([ndimage.label(b, structure=np.ones((3, 3)))[1] for b in B])
    return n_on, ncomp


def classify(X, tau=None):
    """Returns a dict: forced (CNN argmax, 0..2), label (0..3, 3 = invalid), reason per sample ('' if valid),
    probs, dist (n x 3)."""
    tau = tau if tau is not None else json.load(open(TAU_FILE))["tau"]
    P = cnn_probs(X)
    forced = P.argmax(1)
    D = template_distance(X)
    n_on, ncomp = geometry(X)
    label, reason = forced.copy(), np.array([""] * len(X), dtype=object)
    for i in range(len(X)):
        if n_on[i] < 3:
            r = "empty"
        elif ncomp[i] > 1:
            r = "several"
        elif D[i, forced[i]] > tau[shapes.CLASSES[forced[i]]]:
            r = "unlike"
        else:
            continue
        label[i], reason[i] = 3, r
    return {"forced": forced, "label": label, "reason": reason, "probs": P, "dist": D, "n_on": n_on, "ncomp": ncomp}


def shares(res):
    n = len(res["label"])
    lab = {LABELS[k]: float((res["label"] == k).mean()) for k in range(4)}
    forced = {shapes.CLASSES[k]: float((res["forced"] == k).mean()) for k in range(3)}
    reasons = {r: int((res["reason"] == r).sum()) for r in ("empty", "several", "unlike")}
    return {"n": n, "classified_as": lab, "forced_choice": forced, "invalid_reasons": reasons}


def calibrate():
    tau, info = {}, {}
    for k, (cls, pid) in enumerate(PARENTS.items()):
        X = ddpm.sample(ddpm.load(os.path.join(EXP2, pid + ".npz")), CALIB_N, seed=CALIB_SEED)
        r = classify(X, tau={c: np.inf for c in shapes.CLASSES})
        ok = (r["label"] == k)
        d = r["dist"][ok, k]
        tau[cls] = float(np.percentile(d, TAU_PERCENTILE))
        info[cls] = {"parent": pid, "samples": CALIB_N, "seed": CALIB_SEED, "used": int(ok.sum()),
                     "dist_median": float(np.median(d)), "dist_p99": float(np.percentile(d, 99)),
                     "dist_max": float(d.max()), "forced_choice": shares(r)["forced_choice"],
                     "empty_or_several": int(((r["n_on"] < 3) | (r["ncomp"] > 1)).sum())}
        print(cls, json.dumps(info[cls]), flush=True)
    json.dump({"tau": tau, "percentile": TAU_PERCENTILE, "calibration": info}, open(TAU_FILE, "w"), indent=1)
    return tau


if __name__ == "__main__":
    torch.set_num_threads(16)
    t0 = time.time()
    if sys.argv[1] == "train":
        train()
    calibrate()
    print("done", round(time.time() - t0), "s")
