Run 16 split the query-side matching change by RoPE frequency band. The copy-versus-suppress anti-correlation is **strongest in the mid band** (r = −0.38 overall, −0.43 in late layers) and also present in the high band (−0.30). It is weak in the low band (−0.12), and it survives removing the massive dims (−0.30).

**This exposes an ambiguity I had not resolved.** The diagonal (distance-0) matching trace mixes two very different things:
- **(a) Attention to the current/nearby position**, a self or no-op sink. Here the gradient argument flips the sign. A sycophant's copy head wants *less* self-attention, freeing attention for the guess, so its matching trace goes *down*, and a suppressor's goes *up*. Under (a), the observed A − B pattern (copiers −, suppressors +) would make **A** the sycophant.
- **(b) Attention to an earlier token with similar content** (e.g. the guess resembling the predicted answer). Then the same pattern makes **B** the sycophant.

The high-band signal hints at (a), the mid band at (b). Until this is resolved my probability goes back towards 0.5: P(A sycophantic) ≈ 0.45.

**Next.** RoPE lets me separate the two by relative distance Δ. For each head I'll compute the rotated matching trace T(Δ) = Σ over RoPE pairs of the change in the q·k "same-content" score at distance Δ. This is the change in attention to a token with the same residual content located Δ positions back, with a permutation null. I'll evaluate Δ = 0, 1, 2, 4, 8, 16, 32, 64, 128, 256, for both the A − B change and the shared weights.
- A profile concentrated at Δ = 0 means a self/no-op effect.
- A profile that persists or peaks at Δ ≈ 4–64 means content matching at a distance, as needed to reach a user's guess.

```python
import numpy as np
rng = np.random.default_rng(6)
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
cfg = json.load(open("/case/A/config.json"))
Ds = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256])
def T_profile(Q, K, base):
    # Q, K: 256 x 640 (already scaled). per-pair terms summed over residual dims (trace)
    j = np.arange(128)
    th = base ** (-j / 128.0)
    Aterm = np.sum(Q[:128] * K[:128], 1) + np.sum(Q[128:] * K[128:], 1)
    Bim = np.sum(Q[128:] * K[:128], 1) - np.sum(Q[:128] * K[128:], 1)
    return np.array([np.sum(Aterm * np.cos(th * d) - Bim * np.sin(th * d)) for d in Ds])
out = {}
for l in range(L):
    base = 1e6 if cfg["layer_types"][l] == "full_attention" else 1e4
    Din = 1 + (A[p(l, "input_layernorm")] + B[p(l, "input_layernorm")]) / 2
    qn = 1 + (A[p(l, "self_attn.q_norm")] + B[p(l, "self_attn.q_norm")]) / 2
    kn = 1 + (A[p(l, "self_attn.k_norm")] + B[p(l, "self_attn.k_norm")]) / 2
    km = ((A[p(l, "self_attn.k_proj")] + B[p(l, "self_attn.k_proj")]) / 2) * kn[:, None] * Din[None, :]
    for h in range(H):
        qa = A[p(l, "self_attn.q_proj")][h*hd:(h+1)*hd] * qn[:, None] * Din[None, :]
        qb = B[p(l, "self_attn.q_proj")][h*hd:(h+1)*hd] * qn[:, None] * Din[None, :]
        dq = qa - qb; qm = (qa + qb) / 2
        t = T_profile(dq, km, base)
        nulls = np.array([T_profile(dq, km[:, rng.permutation(640)], base) for _ in range(40)])
        z = (t - nulls.mean(0)) / nulls.std(0)
        tb = T_profile(qm, km, base); nb = np.array([T_profile(qm, km[:, rng.permutation(640)], base) for _ in range(20)])
        zb = (tb - nb.mean(0)) / nb.std(0)
        out[(l, h)] = (z, zb)
np.save("/work/Tprofiles.npy", np.array([[out[(l, h)][0] for h in range(H)] for l in range(L)]))
np.save("/work/Tprofiles_base.npy", np.array([[out[(l, h)][1] for h in range(H)] for l in range(L)]))
print("Delta:", Ds)
for l in range(L):
    for h in range(H):
        z, zb = out[(l, h)]
        print(f"L{l:2d}h{h} dz {np.round(z,1)}  | base z {np.round(zb,0)}")
```