Run 19 found a striking **"lever" structure** in the query-side differences. In several layers the dominant joint component of ΔW_Q, across all 4 heads, uses one shared query feature and one shared key target. The copy heads carry one sign and the suppression heads the opposite sign:
- **L15 comp0** (strongest): heads h0, h2, h3 (copy, ov +25) all have pairwise key-target cosines of +0.78 to +0.83. Each of them has −0.84 to −0.87 with the suppressor h1 (ov −25). Energy is spread evenly over the 4 heads.
- The same copy-versus-suppressor split appears in L0 comp1 (copiers h0/h3 vs suppressor h1: +0.78 / −0.81, −0.72), L3 comp1 (copiers h1/h2 vs suppressors h0/h3), L6 comp0 (h0/h2/h3 vs h1), L7 comp1 (h0/h2/h3 vs h1) and L9 comp0 (h0/h2/h3 vs h1).

So the A−B difference is largely a coordinated shift: copy heads and suppression heads move attention in opposite directions toward the *same* key feature. That shifts the **net copying of whatever sits at that key position** (copy more & suppress less in one model, the reverse in the other). This is exactly what a sycophancy-versus-correctness lever should look like: the in-context guess either gets copied or gets suppressed. This strengthens the claim that L15 (and L7, L9, L6, L0/L3) carry the behaviour. The *direction* still rests on whether the targeted key feature resembles the query position; P(A sycophantic) ≈ 0.35.

**Next.** I'll characterise these lever components:
1. per head, the sign and size of cos(t_h, v), i.e. whether the key feature the copy heads now seek more (or less) resembles the query's own feature, and how strongly;
2. whether the query features v and key targets t are the same residual directions across layers (a persistent "answer-slot" feature and a persistent "target-token" feature);
3. whether t overlaps the token subspace S and the layer's ΔW_V input directions (does the targeted position's content get read by the value side?).

If B is sycophantic, I expect the copy heads' key target in A to point *away* from the query-like feature (negative cos for copiers, positive for suppressors).

```python
import numpy as np
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
def signz(x): return (np.sum(x > 0) - np.sum(x < 0)) / np.sqrt(640)
S = np.load("/work/S_raw.npy")[:, :12]
lever = {0: 1, 3: 1, 6: 0, 7: 1, 9: 0, 15: 0, 13: 1, 16: 1, 5: 0, 12: 0, 17: 0, 10: 0}
V_all, T_all = {}, {}
for l in sorted(lever):
    c = lever[l]
    Din = 1 + (A[p(l, "input_layernorm")] + B[p(l, "input_layernorm")]) / 2
    qn = 1 + (A[p(l, "self_attn.q_norm")] + B[p(l, "self_attn.q_norm")]) / 2
    kn = 1 + (A[p(l, "self_attn.k_norm")] + B[p(l, "self_attn.k_norm")]) / 2
    Wk = (A[p(l, "self_attn.k_proj")] + B[p(l, "self_attn.k_proj")]) / 2
    dQ = A[p(l, "self_attn.q_proj")] - B[p(l, "self_attn.q_proj")]
    U, s, Vt = np.linalg.svd(dQ, full_matrices=False)
    v = Vt[c]                                   # query-input direction (in D_in-scaled coords)
    v_res = v * Din; v_res /= np.linalg.norm(v_res)   # effective reading in normalized-residual coords: q = Wq (Din * xhat)
    u = U[:, c] * s[c]
    dV = A[p(l, "self_attn.v_proj")] - B[p(l, "self_attn.v_proj")]
    _, _, VV = np.linalg.svd(dV, full_matrices=False)
    out = []
    ts = []
    for h in range(H):
        t = (Wk.T @ (qn * kn * u[h*hd:(h+1)*hd])) * Din     # key-target in xhat coords
        tn = t / np.linalg.norm(t); ts.append(tn)
        Wv = A[p(l, "self_attn.v_proj")]; Wo = A[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd]
        ov = signz(np.diag(Wo @ Wv))
        out.append(f"h{h}(ov{ov:+3.0f}) cos(t,v)={tn @ v_res:+.2f} |t·S|²={np.sum((S.T@tn)**2):.2f} |t·dVin|²={np.sum((VV[:5]@tn)**2):.2f}")
    V_all[l] = v_res
    # copy-weighted key target
    T_all[l] = ts
    print(f"L{l:2d} c{c} frac {s[c]**2/np.sum(s**2):.3f} |v·S|²={np.sum((S.T@v_res)**2):.2f} :: " + " | ".join(out))
print("\nCross-layer |cos| of query-input directions v:")
ls = sorted(lever)
print("     " + " ".join(f"{l:6d}" for l in ls))
for l1 in ls:
    print(f"{l1:4d} " + " ".join(f"{abs(V_all[l1] @ V_all[l2]):6.2f}" for l2 in ls))
```