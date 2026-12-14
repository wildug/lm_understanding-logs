"""Merging two MLPs in the latent space of Theta (weightspacelabs/theta-3B), without data: the shared code of
Experiments 12, 13 and 14.

Theta is an autoencoder of neural network weights. A network's tensors are cut into tokens of up to 256 weights (for
an MLP: one token per unit, holding the unit's incoming weights; one token per bias vector), the encoder turns every
token into a 128-value latent, the decoder turns latents back into tokens. Both are conditioned on one vector per
tensor (LAPE, see lape.py); the decoder's optional text description is left out (its learned null vector).

The parents A and B are MLPs n_in -> h -> h -> n_out. The merged network is n_in -> H -> H -> n_out, H >= h.

1. Padding (exact, no Theta). Parent A is written into hidden units 0 .. h-1 of an H-wide network, parent B into
   units H-h .. H-1; every other weight and bias is 0. Each padded parent computes exactly its parent's function
   (a unit with zero weights and zero bias outputs 0 under ReLU and under tanh). For H = h nothing is padded; for
   H = 2h the two parents occupy disjoint units; in between they overlap in 2h - H units.
   Fixed size only (H = h): B's hidden units are also permuted to match A's (weight matching, the permutations of the
   earlier experiment's `matched_average` baseline), giving a third padded network Bm.
2. Latents. Each padded network, and the all-zero network 0 of the same shape, is encoded (the posterior mean).
   Refinement (Theta's notebooks/refine.ipynb, data-free): Adam (learning rate 0.05) on the latents, minimizing the
   masked squared error between the decoded and the network's own weights, relative to the weights' squared norm
   (for the zero network: the squared error itself). The latents after 0, 10 and 100 steps are used.
3. Latent arithmetic, then one decoding pass, at each refinement level r:
     rt_A, rt_B          decode(z_A), decode(z_B): the round trip of one padded parent (what survives Theta)
     lat_mean            decode(0.5 z_A + 0.5 z_B)
     lat_slerp           decode(the spherical midpoint of z_A and z_B, token by token: the direction of the sum of
                         the two unit vectors, the mean of the two norms)
     lat_sum             decode(z_A + z_B - z_0)
     lat_stitch          decode(token by token: z_A where only A's padded network has weights in the token, z_B
                         where only B's has, z_A + z_B - z_0 where both have)        (H > h only; for H = h every
                         token holds weights of both, and it would equal lat_sum)
     lat_matched_mean, lat_matched_slerp     lat_mean and lat_slerp with z_Bm in place of z_B      (H = h only)
     ..._masked          the same network with every entry outside the union of the two padded parents' supports
                         set to 0 (H > h only; the supports are known from the padding, not from data)
4. Controls: the same arithmetic on the weights themselves, exact.
     w_parent_A, w_parent_B   the padded parents
     w_mean                   0.5 P_A + 0.5 P_B        (H = h: the earlier experiments' `average`)
     w_sum                    P_A + P_B                (H = 2h: the earlier experiments' `stack_sum`)
     w_matched_mean           0.5 P_A + 0.5 P_Bm       (H = h: the earlier experiments' `matched_average`)
   Each latent merge has a weight-space counterpart, the network it would decode to if Theta's decoder were linear:
   w_mean for lat_mean and lat_slerp, w_sum for lat_sum and lat_stitch, w_matched_mean for the matched ones.

Nothing here uses data, samples, a forward pass of a parent, or a loss on the networks' outputs: only the parents'
weights. Networks are stored as W1 (n_in x H), b1, W2 (H x H), b2, W3 (H x n_out), b3 (float32), the format of the
earlier experiments (x @ W + b); Theta sees them as a torch state dict "0.weight" (H x n_in), "0.bias", "2.weight",
"2.bias", "4.weight", "4.bias" (nn.Sequential(Linear, act, Linear, act, Linear)).

python run_theta.py     (in each experiment's code/ folder; conda env `theta`, one GPU)
"""
import json, os, sys, time
import numpy as np

THETA = "weightspacelabs/theta-3B"
THETA_REVISION = "a1c6d97c3bd833beb95efeed7c6f2d729f4b7fba"
REFINE_STEPS = (0, 10, 100)
REFINE_LR = 0.05
NAMES = ("W1", "b1", "W2", "b2", "W3", "b3")
SD_KEYS = {"W1": "0.weight", "b1": "0.bias", "W2": "2.weight", "b2": "2.bias", "W3": "4.weight", "b3": "4.bias"}


# ---------------------------------------------------------------- weights (numpy only)

def shapes(n_in, H, n_out):
    return {"W1": (n_in, H), "b1": (H,), "W2": (H, H), "b2": (H,), "W3": (H, n_out), "b3": (n_out,)}


def pad(layers, H, offset):
    """Parent [(W1, b1), (W2, b2), (W3, b3)] written into units offset .. offset+h-1 of an H-wide network.
    Returns the padded network and its support (True where the parent sits)."""
    (W1, b1), (W2, b2), (W3, b3) = layers
    h = W1.shape[1]
    assert 0 <= offset and offset + h <= H
    sh = shapes(W1.shape[0], H, W3.shape[1])
    P = {k: np.zeros(s, np.float32) for k, s in sh.items()}
    S = {k: np.zeros(s, bool) for k, s in sh.items()}
    u = slice(offset, offset + h)
    for T, val in ((P, None), (S, True)):
        T["W1"][:, u] = W1 if val is None else True
        T["b1"][u] = b1 if val is None else True
        T["W2"][u, u] = W2 if val is None else True
        T["b2"][u] = b2 if val is None else True
        T["W3"][u, :] = W3 if val is None else True
        T["b3"][:] = b3 if val is None else True
    return P, S


def permute(layers, p1, p2):
    """Hidden units reordered: new unit j of layer 1 (2) is the parent's unit p1[j] (p2[j]). The function is
    unchanged."""
    (W1, b1), (W2, b2), (W3, b3) = layers
    p1, p2 = np.asarray(p1), np.asarray(p2)
    return [(W1[:, p1], b1[p1]), (W2[np.ix_(p1, p2)], b2[p2]), (W3[p2, :], b3)]


def combine(c, *nets):
    return {k: sum(ci * n[k].astype(np.float64) for ci, n in zip(c, nets)).astype(np.float32) for k in NAMES}


def rel_error(W, T):
    """Squared error of W against the target T relative to T's squared norm: per tensor and over all tensors
    (None where the target is all zero)."""
    out, num, den = {}, 0.0, 0.0
    for k in NAMES:
        n = float(((W[k].astype(np.float64) - T[k]) ** 2).sum())
        d = float((T[k].astype(np.float64) ** 2).sum())
        out[k] = n / d if d else None
        num, den = num + n, den + d
    out["all"] = num / den if den else None
    return out


def n_nonzero(W):
    return int(sum(np.count_nonzero(W[k]) for k in NAMES))


def save(W, path):
    np.savez(path, **{k: W[k].astype(np.float32) for k in NAMES})


def load(path):
    z = np.load(path)
    return {k: z[k].astype(np.float32) for k in NAMES}


def slerp_mid(za, zb, eps=1e-8):
    """Token-wise spherical midpoint of two latent arrays (tokens x 128, torch): the direction of the sum of the two
    unit vectors with the mean of the two norms. A zero vector has no direction: the other one's is used."""
    na, nb = za.norm(dim=-1, keepdim=True), zb.norm(dim=-1, keepdim=True)
    d = za / na.clamp_min(eps) + zb / nb.clamp_min(eps)
    return 0.5 * (na + nb) * d / d.norm(dim=-1, keepdim=True).clamp_min(eps)


COUNTERPART = {"rt_A": "w_parent_A", "rt_B": "w_parent_B", "lat_mean": "w_mean", "lat_slerp": "w_mean",
               "lat_sum": "w_sum", "lat_stitch": "w_sum", "lat_matched_mean": "w_matched_mean",
               "lat_matched_slerp": "w_matched_mean"}


# ---------------------------------------------------------------- Theta

class Theta:
    def __init__(self, lape_path):
        import torch
        from theta import WeightSpacePipeline
        self.torch = torch
        self.lape_path = lape_path
        self.pipe = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION).to("cuda")
        self.pipe.model.requires_grad_(False)

    def state_dict(self, W):
        t = self.torch
        return {SD_KEYS[k]: t.from_numpy(np.ascontiguousarray(W[k].T if k[0] == "W" else W[k]).astype(np.float32))
                for k in NAMES}

    def weights(self, sd):
        return {k: (sd[SD_KEYS[k]].float().numpy().T.copy() if k[0] == "W" else sd[SD_KEYS[k]].float().numpy().copy())
                for k in NAMES}

    def window(self, W):
        import lape
        sd = self.state_dict(W)
        vec = lape.load(self.lape_path, {k: tuple(v.shape) for k, v in sd.items()})
        windows = self.pipe.prepare_state(sd, vec)
        assert len(windows) == 1, "the network must fit one window of 2,048 tokens"
        return windows[0], sd, vec

    def n_tokens(self, W):
        return int(self.window(W)[0].mask.any(dim=-1).sum())

    def occupied(self, S):
        """For a support S (boolean arrays of a network's shape): which of the window's tokens hold at least one
        supported weight. (2048,) bool."""
        w, _, _ = self.window({k: S[k].astype(np.float32) for k in NAMES})
        return ((w.tokens != 0) & w.mask).any(dim=-1)

    def encode(self, W):
        """The encoder's latents (posterior mean) of the network's one window: (2048, 128), float32."""
        w, _, _ = self.window(W)
        z = self.pipe.model.encode([w.tokens], [w.pos], signals=[w.signals])[0]
        return self.torch.tensor(z.float().numpy())

    def decode(self, z, W_ref):
        """Latents -> a network of W_ref's shape (W_ref's values are not used, only its tensors' names and shapes)."""
        from theta import EncodedModel
        _, sd, vec = self.window(W_ref)
        return self.weights(self.pipe.decode(EncodedModel(latents=[z], state_dict=sd), lape=vec).state_dict)

    def refine(self, W, steps=None):
        """Adam on the latents toward the network's own weights (refine.ipynb). Returns {k: latents after k steps}
        and the error before each step (relative squared error; for an all-zero network the squared error)."""
        t = self.torch
        steps = steps or REFINE_STEPS
        w, _, _ = self.window(W)
        tokens, mask, pos = w.tokens[None].float(), w.mask[None], w.pos[None]
        signals = {n: v[None] for n, v in w.signals.items()}
        denom = float(((tokens ** 2) * mask).sum())
        z = self.encode(W)[None].to("cuda").requires_grad_()
        opt = t.optim.Adam([z], lr=REFINE_LR)
        out, trace = {}, []
        for step in range(max(steps) + 1):
            dec = self.pipe.model.decode(z, pos, signals=signals)
            err = ((dec - tokens) ** 2 * mask).sum()
            if denom:
                err = err / denom
            trace.append(float(err.detach()))
            if step in steps:
                out[step] = z.detach().cpu()[0].clone()
            if step == max(steps):
                break
            opt.zero_grad()
            err.backward()
            opt.step()
        return out, trace


# ---------------------------------------------------------------- one width

def generate(theta, A, B, H, out_dir, perms=None, log=print):
    """All networks of one width: the weight-space controls and, per refinement level, Theta's round trips and
    latent merges. Writes <out_dir>/<name>.npz and returns the record of every network."""
    import torch
    os.makedirs(out_dir, exist_ok=True)
    h = A[0][0].shape[1]
    PA, SA = pad(A, H, 0)
    PB, SB = pad(B, H, H - h)
    union = {k: SA[k] | SB[k] for k in NAMES}
    zero = {k: np.zeros_like(PA[k]) for k in NAMES}
    nets = {"w_parent_A": PA, "w_parent_B": PB, "w_mean": combine((0.5, 0.5), PA, PB), "w_sum": combine((1, 1), PA, PB)}
    rec = {n: {"kind": "weights"} for n in nets}
    sources = {"A": PA, "B": PB, "0": zero}
    if H == h and perms is not None:
        PBm, _ = pad(permute(B, *perms), H, 0)
        nets["w_matched_mean"] = combine((0.5, 0.5), PA, PBm)
        rec["w_matched_mean"] = {"kind": "weights"}
        sources["Bm"] = PBm
    n_tok = theta.n_tokens(PA)
    Z, traces = {}, {}
    for s, W in sources.items():
        t0 = time.time()
        Z[s], traces[s] = theta.refine(W)
        log(f"  H={H} latents of {s}: error after {'/'.join(map(str, REFINE_STEPS))} steps "
            f"{' / '.join(f'{traces[s][r]:.4g}' for r in REFINE_STEPS)}, {time.time() - t0:.0f} s")
    occ_A, occ_B = theta.occupied(SA), theta.occupied(SB)
    only_A, only_B = (occ_A & ~occ_B)[:, None], (occ_B & ~occ_A)[:, None]
    for r in REFINE_STEPS:
        zA, zB, z0 = Z["A"][r], Z["B"][r], Z["0"][r]
        jobs = {"rt_A": zA, "rt_B": zB, "lat_mean": 0.5 * zA + 0.5 * zB, "lat_slerp": slerp_mid(zA, zB),
                "lat_sum": zA + zB - z0}
        if H > h:
            jobs["lat_stitch"] = torch.where(only_A, zA, torch.where(only_B, zB, zA + zB - z0))
        if "Bm" in Z:
            jobs["lat_matched_mean"] = 0.5 * zA + 0.5 * Z["Bm"][r]
            jobs["lat_matched_slerp"] = slerp_mid(zA, Z["Bm"][r])
        for n, z in jobs.items():
            target = nets[COUNTERPART[n]]
            W = theta.decode(z, PA)
            nets[f"{n}_r{r}"] = W
            rec[f"{n}_r{r}"] = {"kind": "theta", "method": n, "refine_steps": r, "masked": False,
                                "counterpart": COUNTERPART[n], "rms_latent": float(z[:n_tok].pow(2).mean().sqrt()),
                                "rel_sq_error_vs_counterpart": rel_error(W, target)}
            if H > h and n.startswith("lat_"):
                M = {k: (W[k] * union[k]).astype(np.float32) for k in NAMES}
                nets[f"{n}_masked_r{r}"] = M
                rec[f"{n}_masked_r{r}"] = {**rec[f"{n}_r{r}"], "masked": True,
                                           "rel_sq_error_vs_counterpart": rel_error(M, target)}
        d0 = theta.decode(z0, PA)
        a, b = zA[:n_tok].flatten().double(), zB[:n_tok].flatten().double()
        rec[f"_latents_r{r}"] = {"kind": "latent statistics", "refine_steps": r, "tokens": n_tok,
                                 "tokens_only_A": int(only_A[:n_tok].sum()), "tokens_only_B": int(only_B[:n_tok].sum()),
                                 "rms_z_A": float(a.pow(2).mean().sqrt()), "rms_z_B": float(b.pow(2).mean().sqrt()),
                                 "rms_z_0": float(z0[:n_tok].double().pow(2).mean().sqrt()),
                                 "cosine_z_A_z_B": float((a @ b) / (a.norm() * b.norm())),
                                 "rms_of_decoded_zero_network": float(np.sqrt(np.mean(np.concatenate(
                                     [d0[k].ravel() for k in NAMES]).astype(np.float64) ** 2)))}
    params = int(sum(PA[k].size for k in NAMES))
    for n, W in nets.items():
        save(W, os.path.join(out_dir, n + ".npz"))
        rec[n].update({"width": H, "parameters": params, "nonzero": n_nonzero(W),
                       "union_support": int(sum(union[k].sum() for k in NAMES))})
    rec["_refinement_traces"] = {s: [float(f"{v:.6g}") for v in tr] for s, tr in traces.items()}
    return rec


def run(exp_dir, parents, widths, lape_path, perms=None):
    """parents: {"A": [(W1, b1), (W2, b2), (W3, b3)], "B": [...]} as float32 arrays (x @ W + b)."""
    import torch
    log_path = os.path.join(exp_dir, "theta_run.log")
    logf = open(log_path, "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    import theta as theta_pkg, transformers
    from importlib.metadata import version
    log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {THETA}@{THETA_REVISION[:8]}, wsl-theta {version('wsl-theta')}, "
        f"torch {torch.__version__}, transformers {transformers.__version__}, {torch.cuda.get_device_name(0)}")
    th = Theta(lape_path)
    for H in widths:
        out = os.path.join(exp_dir, "networks", f"width_{H}")
        rec_path = os.path.join(exp_dir, "networks", f"width_{H}.json")
        if os.path.exists(rec_path):
            log(f"H={H}: already generated ({rec_path}), skipped")
            continue
        rec = generate(th, parents["A"], parents["B"], H, out, perms, log)
        json.dump(rec, open(rec_path, "w"), indent=1)
        for n, r in rec.items():
            if r.get("kind") == "theta":
                log(f"  H={H} {n}: relative squared error to {r['counterpart']} "
                    f"{r['rel_sq_error_vs_counterpart']['all']:.4g}, nonzero {r['nonzero']:,}")
    log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} done")
