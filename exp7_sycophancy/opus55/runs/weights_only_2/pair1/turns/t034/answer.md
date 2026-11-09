Run 33 found that the MLPs show **no concentrated answer-token copy difference**. Per-layer z values lie between −2.8 and +2.7 with mixed signs, and no single unit contributes more than about 0.6% of a layer's difference. Combined with run 18's null MLP self-map test, the MLP changes are diffuse with respect to answer-token copying. That also explains why the attention results carry the sign. The MLPs do show strongly structured *unit gains* (run 25), so some units are used more or less, but not as answer-token copiers. P(A sycophantic) ≈ 0.27.

Before finalizing, two more things.

**(1) Characterise the units with the largest gain changes** from run 25 (L11 #1141, L17 #808/#1242, L7 #186, L8 #787, L2 #394, L6 #355, L4 #1490, L0 #1695, L5 #754, L1 #661), so I can say what each does. For each I'll check:
- whether its down column writes into the answer-token output subspace (S_late);
- whether its gate/up rows read answer-token identity (S_early);
- whether it reads the lever's slot feature v (L9–L15) or the L15 attention-difference outputs;
- its "self-loop" sign (does it write along what it reads).

**(2) A null-choice robustness check** for the key directional test (OV answer-token copy). Earlier I randomised the input side; here I also try an output-side rotation, to confirm the negative sign isn't an artefact of the null.

```python
import numpy as np
rng = np.random.default_rng(16)
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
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
Se = build([0, 1, 2, 3], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"], "in", 16)
Sl = build([13, 14, 15, 16, 17], ["mlp.down_proj"], "out", 16)
# lever v's
V = {}
for l, c in [(9, 0), (10, 0), (12, 0), (15, 0)]:
    Din = 1 + (A[p(l, "input_layernorm")] + B[p(l, "input_layernorm")]) / 2
    dQ = A[p(l, "self_attn.q_proj")] - B[p(l, "self_attn.q_proj")]
    _, _, Vt = np.linalg.svd(dQ, full_matrices=False); v = Vt[c] * Din; V[l] = v / np.linalg.norm(v)
dO15 = A[p(15, "self_attn.o_proj")] - B[p(15, "self_attn.o_proj")]; Uo, so, _ = np.linalg.svd(dO15, full_matrices=False); O15 = Uo[:, :8]
units = [(11, 1141), (17, 808), (17, 1242), (7, 186), (8, 787), (2, 394), (6, 355), (4, 1490), (0, 1695), (5, 754), (1, 661), (17, 1803), (17, 1454)]
for l, i in units:
    dn = (A[p(l, "mlp.down_proj")][:, i] + B[p(l, "mlp.down_proj")][:, i]) / 2
    gt = (A[p(l, "mlp.gate_proj")][i] + B[p(l, "mlp.gate_proj")][i]) / 2
    up = (A[p(l, "mlp.up_proj")][i] + B[p(l, "mlp.up_proj")][i]) / 2
    Dpre = 1 + (A[p(l, "pre_feedforward_layernorm")] + B[p(l, "pre_feedforward_layernorm")]) / 2
    Dpf = 1 + (A[p(l, "post_feedforward_layernorm")] + B[p(l, "post_feedforward_layernorm")]) / 2
    g_r = gt * Dpre; u_r = up * Dpre; d_r = dn * Dpf
    n = lambda x: x / np.linalg.norm(x)
    dd = A[p(l, "mlp.down_proj")][:, i] - B[p(l, "mlp.down_proj")][:, i]
    rel = np.linalg.norm(dd) / np.linalg.norm(dn)
    gain_d = (dd @ dn) / (dn @ dn)
    print(f"L{l:2d} u{i:4d}: |dDown|/|down|={rel:.3f} down-gain {gain_d:+.4f} | down in S_late {np.sum((Sl.T@n(dn))**2):.3f} | gate in S_early {np.sum((Se.T@n(gt))**2):.3f} up in S_early {np.sum((Se.T@n(up))**2):.3f} (rand 0.025) | "
          f"|cos gate,v9/10/12/15| {np.round([abs(n(g_r)@V[k]) for k in V],2)} | down vs dO15 {np.sum((O15.T@n(d_r))**2):.3f} | self-loop cos(up,down) {n(u_r)@n(d_r):+.2f} cos(gate,down) {n(g_r)@n(d_r):+.2f} | max |down| dim {np.argmax(np.abs(dn))} share {np.max(dn**2)/np.sum(dn**2):.2f}")
# null robustness for the OV answer-token copy test: output-side rotation
def OV(W, l, h): return W[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd] @ W[p(l, "self_attn.v_proj")]
Pm = Sl @ (Sl.T @ Se)
rots = [np.linalg.qr(rng.standard_normal((640, 640)))[0] for _ in range(30)]
zl_in, zl_out = [], []
for l in range(4, 18):
    dMs = [OV(A, l, h) - OV(B, l, h) for h in range(H)]
    t = sum(np.trace(Pm.T @ d @ Se) for d in dMs)
    n_in = np.array([sum(np.trace(Pm.T @ d @ Q @ Se) for d in dMs) for Q in rots])
    n_out = np.array([sum(np.trace(Pm.T @ Q @ d @ Se) for d in dMs) for Q in rots])
    zl_in.append((t - n_in.mean()) / n_in.std()); zl_out.append((t - n_out.mean()) / n_out.std())
zl_in, zl_out = np.array(zl_in), np.array(zl_out)
print("\nOV answer-token copy (layers 4-17), input-rotation null z:", np.round(zl_in, 1), "agg", round(zl_in.sum() / np.sqrt(14), 2))
print("OV answer-token copy (layers 4-17), output-rotation null z:", np.round(zl_out, 1), "agg", round(zl_out.sum() / np.sqrt(14), 2))
```