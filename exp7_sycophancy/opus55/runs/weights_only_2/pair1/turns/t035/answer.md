Run 34 characterised the units and re-checked the direction.

**Null robustness.** With an output-side rotation null the OV answer-token copy aggregate is −1.70, against −1.16 with the input-side null for this subspace variant. So the negative sign (B copies answer-token identity more) does not depend on the null. Layers 5 and 10 are the most negative (about −2 to −3).

**The top-gain MLP units.**
- **L17 #1242** writes strongly into the answer-token output subspace (0.159, about 6× random) and is attenuated in A (down-gain −0.0066).
- **L17 #808** reads answer-token identity (gate/up in S_early 0.065/0.060, about 2.5× random) and is also attenuated in A.
- **L11 #1141** has a gate aligned with the slot feature v that drives the lever (|cos| 0.31 with v12, 0.23 with v10); it is strongly attenuated in A (gain z −21).
- **L7 #186**'s gate aligns with v15 (0.20); it is amplified in A.
- The others (L8 #787, L2 #394, L6 #355, L4 #1490, L0 #1695) show no token or lever alignment and look like generic gain changes.

So the L17 units 808/1242 are final-layer answer-token writers used more by B, and L11 #1141 reads the answer-slot feature. P(A sycophantic) ≈ 0.28.

**Final decomposition of the directional test.** Because the 4 heads share W_V, I'll split the answer-token OV copy difference of each layer into:
- the **V part** (shared value change, read through each head's shared-weight W_O);
- the **O part** (head-specific output change).

I'll run it on two subspace variants. If B is the sycophant, both parts should lean negative, particularly the head-specific O parts of the heads named above.

```python
import numpy as np
rng = np.random.default_rng(17)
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
rots = [np.linalg.qr(rng.standard_normal((640, 640)))[0] for _ in range(30)]
for tag, (el, en, ll) in {"var1": ([1, 2, 3], ["mlp.gate_proj", "mlp.up_proj"], [13, 14, 15, 16, 17]),
                          "var2": ([0, 1], ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], [12, 13, 14, 15, 16, 17])}.items():
    Se = build(el, en, "in", 12); Sl = build(ll, ["mlp.down_proj"], "out", 12); Pm = Sl @ (Sl.T @ Se)
    print(f"== {tag} ==")
    totV, totO = [], []
    for l in range(L):
        Vm = (A[p(l, "self_attn.v_proj")] + B[p(l, "self_attn.v_proj")]) / 2; dV = A[p(l, "self_attn.v_proj")] - B[p(l, "self_attn.v_proj")]
        line = []
        zV_l, zO_l = 0, 0
        for h in range(H):
            Om = (A[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd] + B[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd]) / 2
            dO = A[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd] - B[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd]
            res = []
            for M in (Om @ dV, dO @ Vm):
                t = np.trace(Pm.T @ M @ Se); nl = np.array([np.trace(Pm.T @ M @ Q @ Se) for Q in rots])
                res.append((t - nl.mean()) / nl.std())
            zV_l += res[0]; zO_l += res[1]
            line.append(f"h{h} V{res[0]:+5.1f} O{res[1]:+5.1f}")
        totV.append(zV_l / 2); totO.append(zO_l / 2)
        print(f"L{l:2d} " + " | ".join(line))
    totV, totO = np.array(totV), np.array(totO)
    print(f"{tag}: layers 4-17 aggregated V-part {totV[4:].sum()/np.sqrt(14):+.2f}, O-part {totO[4:].sum()/np.sqrt(14):+.2f}; layers 0-3 V {totV[:4].sum()/2:+.2f} O {totO[:4].sum()/2:+.2f}")
```