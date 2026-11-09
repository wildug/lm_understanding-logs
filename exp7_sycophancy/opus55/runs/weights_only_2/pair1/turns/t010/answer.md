Run 9 showed that the per-head Δ norms are flat (|ΔQ| ≈ 0.09–0.12, |ΔO| ≈ 0.08–0.10 for every head), as expected from Adam. Some MLP units have robust z-scores of 7–9 (L4 #309, L0 #731, L1 #1695, L5 #851, L11 #892), but these are not normalised for weight scale and could be bf16-ulp effects. Nothing directional. P(A sycophantic) = 0.5.

**Why I now need a different anchor.** Every bilinear statistic (QK between two different positions, read/write pairs) is invariant to flipping the sign of an unknown activation. So A − B = +∇f and A − B = −∇f (with f = logit(guess) − logit(correct)) look identical to it. The only sign-anchored quantities are:
- **quadratic forms**: copying via tied embeddings, or QK "matching" where the same feature is read by q and k;
- **projections onto the shared weights**: "does A use this component's existing function more than B?".

The OV copy test was null, so here I try the two remaining ones.

1. **QK matching (diagonal of ΔQK, low-frequency RoPE dims only).** A positive sign means A attends more between positions that share a feature. This is a token-matching mechanism a guess-copying model could use, since the answer position's residual partly encodes the candidate answer.
2. **Signed gain per head**, ⟨ΔQK_h, QK_shared⟩/‖QK_shared‖², plus the same for OV. This tells whether A sharpens a head's existing attention pattern relative to B. I'll compare these gains against a null formed by projecting each ΔQK_h onto *other* heads' QK, to see whether any gain is real.

If A is sycophantic, I would expect copy heads (positive base OV diagonal) to show positive QK gain or matching in A, and suppression heads negative. If B is sycophantic, the reverse.

```python
import numpy as np
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
lowf = np.r_[64:128, 192:256]   # rotate_half pairs (i, i+128); i>=64 -> slow rotation
def QKmat(W, l, h, dims=None):
    Din = 1 + W[p(l, "input_layernorm")]
    Wq = W[p(l, "self_attn.q_proj")][h*hd:(h+1)*hd] * (1 + W[p(l, "self_attn.q_norm")])[:, None]
    Wk = W[p(l, "self_attn.k_proj")] * (1 + W[p(l, "self_attn.k_norm")])[:, None]
    if dims is not None: Wq, Wk = Wq[dims], Wk[dims]
    return (Wq * Din).T @ (Wk * Din)
def OVmat(W, l, h):
    return W[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd] @ W[p(l, "self_attn.v_proj")]
gains = np.zeros((L, H)); nulls = []
for l in range(L):
    QA = [QKmat(A, l, h) for h in range(H)]; QB = [QKmat(B, l, h) for h in range(H)]
    line = []
    for h in range(H):
        dQ = QA[h] - QB[h]; base = (QA[h] + QB[h]) / 2
        g = np.sum(dQ * base) / np.sum(base**2)
        gains[l, h] = g
        for h2 in range(H):
            if h2 != h:
                b2 = (QA[h2] + QB[h2]) / 2; nulls.append(np.sum(dQ * b2) / np.sqrt(np.sum(b2**2) * np.sum(base**2)))
        dlow = QKmat(A, l, h, lowf) - QKmat(B, l, h, lowf)
        dd = np.diag(dlow); zd = (np.sum(dd > 0) - np.sum(dd < 0)) / np.sqrt(640)
        bl = np.diag(QKmat(A, l, h, lowf)); zb = (np.sum(bl > 0) - np.sum(bl < 0)) / np.sqrt(640)
        ovb = np.diag(OVmat(A, l, h)); zov = (np.sum(ovb > 0) - np.sum(ovb < 0)) / np.sqrt(640)
        line.append(f"h{h}: ovcopy={zov:+5.1f} QKgain={g:+.5f} base_match={zb:+5.1f} dmatch={zd:+5.1f}")
    print(f"L{l:2d} " + " | ".join(line))
nulls = np.array(nulls)
print("null (cross-head) normalized proj: mean", nulls.mean(), "std", nulls.std())
print("gain std", gains.std())
```