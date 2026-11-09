Run 18 showed that the MLP self-maps (linearised down·up and down·gate) have **no** sign-structured differences: every layer has |z| ≤ 2.4, while the shared maps show strong structure (|z| ≈ 20–25). Together with run 8's null OV result, this means the A−B difference is **not** in what components write. The only clearly sign-structured difference is in **where attention heads look (QK)**: the query-side content matching. P(A sycophantic) ≈ 0.35.

**The open issue.** The matching-based direction depends on which earlier tokens the heads match:
- If the user's guess resembles the answer slot more than the other attended tokens do, the sycophant's copy heads gain matching. Then the pattern (A: copiers −, suppressors +) means **B** is sycophantic.
- If instead the change mainly moves attention away from look-alike template/no-op tokens, the reading reverses.

A discriminating structural check: if the difference implements a single "lever" on one key-position type (such as the user's guess), the heads of a layer should share
- the **same query feature** x_a (input side of ΔW_Q), and
- the **same key target** k* (what the query now seeks),
with copy heads and suppressors carrying **opposite coefficients**.

Since W_K is shared by the 4 heads of a layer, relative coefficient signs between heads of the same layer are sign-anchored. I'll compute, per layer:
1. overlaps of the heads' top query-input directions;
2. overlaps of their key-target directions in residual space, t_h = W_Kᵀ(qn·kn·u_h);
3. the alignment of t_h with ΔW_K's input directions;
4. the relative coefficient signs, read off a joint SVD of the stacked ΔW_Q of all 4 heads.

```python
import numpy as np
A = np.load("/work/A.npz"); B = np.load("/work/B.npz")
L, H, hd = 18, 4, 256
def p(l, n): return f"model.layers.{l}.{n}.weight"
def signz(x): return (np.sum(x > 0) - np.sum(x < 0)) / np.sqrt(640)
for l in range(L):
    Din = 1 + (A[p(l, "input_layernorm")] + B[p(l, "input_layernorm")]) / 2
    qn = 1 + (A[p(l, "self_attn.q_norm")] + B[p(l, "self_attn.q_norm")]) / 2
    kn = 1 + (A[p(l, "self_attn.k_norm")] + B[p(l, "self_attn.k_norm")]) / 2
    Wk = (A[p(l, "self_attn.k_proj")] + B[p(l, "self_attn.k_proj")]) / 2
    dK = A[p(l, "self_attn.k_proj")] - B[p(l, "self_attn.k_proj")]
    _, sK, VK = np.linalg.svd(dK, full_matrices=False)
    dQ = A[p(l, "self_attn.q_proj")] - B[p(l, "self_attn.q_proj")]          # 1024 x 640
    U, s, Vt = np.linalg.svd(dQ, full_matrices=False)
    # joint top components: how is each one distributed across heads, and with what sign pattern?
    comp = []
    for c in range(3):
        u = U[:, c] * s[c]
        e = [np.linalg.norm(u[h*hd:(h+1)*hd])**2 for h in range(H)]; e = np.array(e) / np.sum(e)
        # key target per head of this joint component (residual space), and its sign vs shared K-input direction
        tk = [Wk.T @ (qn * kn * u[h*hd:(h+1)*hd]) for h in range(H)]
        tk = [t / np.linalg.norm(t) for t in tk]
        # pairwise cos between head key-targets (sign meaningful: same x_a for all heads in a joint component)
        cosm = np.array([[tk[i] @ tk[j] for j in range(H)] for i in range(H)])
        comp.append((s[c]**2 / np.sum(s**2), e, cosm, np.abs(np.array([t @ VK[0] for t in tk]))))
    ov = []
    for h in range(H):
        Wv = A[p(l, "self_attn.v_proj")]; Wo = A[p(l, "self_attn.o_proj")][:, h*hd:(h+1)*hd]
        ov.append(signz(np.diag(Wo @ Wv)))
    print(f"L{l:2d} ovcopy {np.round(ov,0)} | joint dQ top3 frac {np.round([c[0] for c in comp],3)}")
    for ci, (fr, e, cosm, kv) in enumerate(comp[:2]):
        print(f"     comp{ci}: head energy {np.round(e,2)} | key-target cos h0-h1 {cosm[0,1]:+.2f} h0-h2 {cosm[0,2]:+.2f} h0-h3 {cosm[0,3]:+.2f} h1-h2 {cosm[1,2]:+.2f} h1-h3 {cosm[1,3]:+.2f} h2-h3 {cosm[2,3]:+.2f} | |cos| with dK top input {np.round(kv,2)}")
```