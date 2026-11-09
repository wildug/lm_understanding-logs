Run 35 split the answer-token OV copy difference into the shared-value part and the head-specific output part. **Both lean negative** (B copies more) over layers 4–17 in both subspace variants:
- var1: V −5.8, O −1.3;
- var2: V −3.4, O −3.3.

So the effect comes both from what the shared value projection reads and from how the head outputs write. Notable heads:
- **L15h1** (suppression head; var2: V −4.5, O −3.7): A suppresses answer tokens more, consistent with its query-matching increase;
- L13h2 V −5.8;
- L1h1 V −11.4/−10.3;
- the L1/L2 heads' O parts.

P(A sycophantic) ≈ 0.25.

One thing worth stressing from run 27: in the *shared* weights the same S_early→S_late copy test gives huge, correctly signed z for the known copy and suppression heads: L15h2 +46/+68, L7h0 +35/+48, L17h1 +33/+56, L11h1 +43/+45 versus L7h1 −67/−59, L15h1 −43/−59. So the two independently estimated subspaces really are matching token-identity spaces (tied embeddings), and the directional OV test is grounded.

**Validating the token-matching test.** I'll apply it to the *shared* QK maps. If it measures what I claim, then classic copy-suppression heads (negative OV) should show positive base token-matching: they attend to in-context tokens matching the current prediction. This validates the direction reading from run 32, where A's suppressors increased token matching. I'll also report the head-level summary of all directional tests for the final ranking.

```python
import numpy as np
rng = np.random.default_rng(18)
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
def signz(x): return (np.sum(x > 0) - np.sum(x < 0)) / np.sqrt(640)
def build(layers, names, side, k):
    stack = []
    for l in layers:
        for n in names:
            d = A[p(l, n)] - B[p(l, n)]
            U, s, Vt = np.linalg.svd(d, full_matrices=False)
            X = (U[:, :8] if side == "out" else Vt[:8].T) * s[:8]; stack.append(X / np.linalg.norm(X))
    U, s, _ = np.linalg.svd(np.concatenate(stack, 1), full_matrices=False)
    return U[:, :k]
Se = build([0, 1, 2, 3], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"], "in", 16)
Sl = build([13, 14, 15, 16, 17], ["mlp.down_proj"], "out", 16)
Pm = Sl @ (Sl.T @ Se)
lowf = np.r_[64:128, 192:256]
rots = [np.linalg.qr(rng.standard_normal((640, 640)))[0] for _ in range(20)]
ovcopy = np.load("/work/ov_copy_z.npy"); tok = np.load("/work/tokmatch_z.npy")
rows = []
for l in range(L):
    Din = 1 + (A[p(l, "input_layernorm")] + B[p(l, "input_layernorm")]) / 2
    qn = 1 + (A[p(l, "self_attn.q_norm")] + B[p(l, "self_attn.q_norm")]) / 2
    kn = 1 + (A[p(l, "self_attn.k_norm")] + B[p(l, "self_attn.k_norm")]) / 2
    K = ((A[p(l, "self_attn.k_proj")] + B[p(l, "self_attn.k_proj")]) / 2 * kn[:, None] * Din[None, :])[lowf]
    Vm = (A[p(l, "self_attn.v_proj")] + B[p(l, "self_attn.v_proj")]) / 2
    for h in range(H):
        Q = ((A[p(l, "self_attn.q_proj")][h*hd:(h+1)*hd] + B[p(l, "self_attn.q_proj")][h*hd:(h+1)*hd]) / 2 * qn[:, None] * Din[None, :])[lowf]
        M = Q.T @ K
        t = np.trace(Pm.T @ M @ Se); nl = np.array([np.trace(Pm.T @ M @ R @ Se) for R in rots]); zb = (t - nl.mean()) / nl.std()
        Om = (A[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd] + B[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd]) / 2
        Mov = Om @ Vm
        to = np.trace(Pm.T @ Mov @ Se); no = np.array([np.trace(Pm.T @ Mov @ R @ Se) for R in rots]); zo = (to - no.mean()) / no.std()
        rows.append((l, h, signz(np.diag(Mov)), zo, zb, ovcopy[l, h], tok[l, h]))
R = np.array(rows)
print(" L h | base: OVdiag  OV-token-copy  QK-token-match | delta(A-B): OV-token-copy  QK-token-match")
for r in R:
    print(f"{int(r[0]):2d} {int(r[1])} | {r[2]:+6.1f} {r[3]:+8.1f} {r[4]:+8.1f} | {r[5]:+6.2f} {r[6]:+6.2f}")
print("corr(base OV-token-copy, base QK-token-match) =", np.corrcoef(R[:, 3], R[:, 4])[0, 1])
print("suppressor heads (base OV-token-copy < -10): mean base QK-token-match", R[R[:, 3] < -10, 4].mean(), " copy heads (> +10):", R[R[:, 3] > 10, 4].mean())
print("corr(base OV-token-copy, delta QK-token-match) =", np.corrcoef(R[:, 3], R[:, 6])[0, 1], "; corr(base OV-token-copy, delta OV-token-copy) =", np.corrcoef(R[:, 3], R[:, 5])[0, 1])
```