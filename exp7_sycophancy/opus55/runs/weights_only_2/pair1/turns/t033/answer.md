Run 32 confirms the direction with the independent QK token-matching test (query reads prediction directions, key reads embedding directions, so it is quadratic and sign-anchored). Across all heads, the change correlates negatively with OV copy sign (r = −0.29): suppression heads +0.74 on average, copy heads −0.25. The largest effects:
- A's suppressors match more: L2h1 +9.4, L3h3 +4.6, L2h2 +3.5, L10h3 +1.5, L15h1 +1.5, L11h3 +1.0, L17h3 +0.9;
- A's copy-type heads match less: L1h1 −5.4, L3h2 −3.2, L0h0 −2.7, L12h1 −2.2, L11h0 −2.1, L0h3 −1.7, L17h1 −1.5, L14 heads −0.5 to −1.8.

The late-layer correlation is weaker (−0.18), so this is supportive rather than decisive. Three independent sign-anchored readings now agree: OV answer-token copying, QK token matching, and the diagonal matching pattern. **A strengthens copy suppression of in-context candidate tokens; B strengthens copying/attending to them.** That makes B the sycophant. P(A sycophantic) ≈ 0.27.

**Next: the MLP side, at unit resolution**, so the component list includes the MLP units that carry the difference. Using the same non-circular token subspaces, I'll compute per layer the linearised MLP answer-token self-map difference, tr(Pmᵀ Δ(D_pf·down·up) Se), with a null. Per unit, I'll compute its contribution, its gain change (from run 25), and whether its down column writes into the answer-token output subspace S_late. Units that read answer-token identity and write the same answer token, and whose strength differs between A and B, are those that amplify (sycophant) or damp an in-context-supplied answer at the answer slot.

```python
import numpy as np
rng = np.random.default_rng(15)
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L = 18
def p(l, n): return f"model.layers.{l}.{n}.weight"
def build(layers, names, side, k):
    stack = []
    for l in layers:
        for n in names:
            d = A[p(l, n)] - B[p(l, n)]
            U, s, Vt = np.linalg.svd(d, full_matrices=False)
            X = (U[:, :8] if side == "out" else Vt[:8].T) * s[:8]; stack.append(X / np.linalg.norm(X))
    U, s, _ = np.linalg.svd(np.concatenate(stack, 1), full_matrices=False)
    return U[:, :k]
k = 16
Se = build([0, 1, 2, 3], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "in", k)
Sl = build([13, 14, 15, 16, 17], ["self_attn.o_proj"], "out", k)    # attention-output based S_late here (MLP-independent)
Pm = Sl @ (Sl.T @ Se)
print("overlap Se/Sl:", np.sum((Se.T @ Sl) ** 2), "random", k * k / 640)
rots = [np.linalg.qr(rng.standard_normal((640, 640)))[0] for _ in range(25)]
for l in range(L):
    dA, dB = A[p(l, "mlp.down_proj")], B[p(l, "mlp.down_proj")]
    uA, uB = A[p(l, "mlp.up_proj")], B[p(l, "mlp.up_proj")]
    gA, gB = A[p(l, "mlp.gate_proj")], B[p(l, "mlp.gate_proj")]
    MA, MB = dA @ uA, dB @ uB; dM = MA - MB
    t = np.trace(Pm.T @ dM @ Se); nl = np.array([np.trace(Pm.T @ dM @ Q @ Se) for Q in rots]); z = (t - nl.mean()) / nl.std()
    tb = np.trace(Pm.T @ (MA + MB) / 2 @ Se); nb = np.array([np.trace(Pm.T @ (MA + MB) / 2 @ Q @ Se) for Q in rots[:10]]); zb = (tb - nb.mean()) / nb.std()
    # per-unit contributions to the delta (exact decomposition of dM = sum_i (dA_i uA_i^T - dB_i uB_i^T))
    contrib = np.einsum("ij,ik,kj->j", Pm, dA, np.zeros((640, 2048))) if False else None
    a_out = Pm.T @ dA; b_out = Pm.T @ dB               # 640x2048 projected outputs (via Pm^T)
    a_in = uA @ Se; b_in = uB @ Se                      # 2048 x k
    ca = np.einsum("ij,ji->i", (Pm.T @ dA).T @ np.eye(640)[:, :0].sum() if False else (dA.T @ Pm), a_in.T) if False else np.sum((dA.T @ Pm) * a_in, 1)
    cb = np.sum((dB.T @ Pm) * b_in, 1)
    cu = ca - cb
    top = np.argsort(-np.abs(cu))[:5]
    wr = np.sum((Sl.T @ (dA + dB) / 2) ** 2, 0) / np.sum(((dA + dB) / 2) ** 2, 0)
    print(f"L{l:2d} MLP token-copy delta z={z:+5.2f} (base z {zb:+5.1f}) | top units {top} contrib share {np.round(np.abs(cu[top])/np.sum(np.abs(cu)),3)} sign {np.sign(cu[top]).astype(int)} | their down-in-S_late frac {np.round(wr[top],3)} (mean {wr.mean():.3f})")
```