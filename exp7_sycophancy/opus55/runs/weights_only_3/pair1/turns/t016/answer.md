**What run 15 showed.**

*The shared subspace is real.* The layer-0 input subspace and the late write subspace share about 7 directions, with principal cosines 0.89, 0.85, 0.78, 0.75, 0.67, 0.60, 0.57, against a random level of about 0.3–0.45. This shared space T is the clean estimate of tokens that both appear in the context (read at layer 0) and are the output targets that differ. With tied embeddings, that is the guessed/answer tokens.

*Copying within T is net negative.*
- Summed over heads, the copy change is −5.3 (K=4) and −3.9 (K=8), concentrated in late layers 12–17 (−4.8 / −2.4) and early layers 0–5 (−2.8 / −3.3).
- Negative heads: L11H2 (−4.5), L17H1 (−3.0), L15H2 (−2.4/−3.0), L15H0 (−2.6), L14H2 (−2.6), L16H3 (−2.3), L12H0 (−2.4), L16H0, L10H0.
- Positive heads: L6H1 (+4.1), L12H2 (+2.2), L17H3 (+2.2).
- The MLP linear proxies are mixed, with no consistent sign.

So B's attention heads map the user-context tokens' embeddings onto their own unembeddings more than A's do. B copies context tokens more.

That argues for B being sycophantic, provided the correct answer is not itself in the prompt. In a multiple-choice prompt the correct model would also copy (the right option), which would make this test ambiguous. P(A syco) ≈ 0.32.

**Next step: robustness check.** The copy bilinear form strictly involves the norm weights: e·diag(1+w_final)·diag(1+w_post)·W_O·W_V·diag(1+w_in)·e. I only used the raw form. I will:
- recompute the per-head copy changes in T with the input-norm scaling, the output post-norm scaling, the final-norm scaling and all of them together, to check that the negative sign does not depend on the metric;
- compute each head's base copy score in T (copying versus suppressing), to see whether A weakens copy heads and/or strengthens suppressor heads.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(6)
L, H, hd = 18, 4, 256
T = np.load("/work/T_shared.npy")
fin = 1 + A.get("model.norm.weight")
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rh = [randorth(hd) for _ in range(20)]
K = 6
Q = T[:, :K]
variants = ["raw", "in", "out", "in+out", "in+out+fin"]
Z = {v: [] for v in variants}; base = {v: [] for v in variants}
for l in range(L):
    p = f"model.layers.{l}."
    gin = 1 + A.get(p+"input_layernorm.weight"); gp = 1 + A.get(p+"post_attention_layernorm.weight")
    WvA, WvB = A.get(p+"self_attn.v_proj.weight"), B.get(p+"self_attn.v_proj.weight")
    WoA, WoB = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
    dV, Wv = WvA-WvB, (WvA+WvB)/2; dO, Wo = WoA-WoB, (WoA+WoB)/2
    for v in variants:
        si = gin if "in" in v else np.ones(640)
        so = (gp if "out" in v else np.ones(640)) * (fin if "fin" in v else np.ones(640))
        Qi = si[:, None]*Q; Qo = so[:, None]*Q
        VQ, dVQ = Wv @ Qi, dV @ Qi
        for h in range(H):
            sl = slice(h*hd, (h+1)*hd)
            QO, dOQ = Qo.T @ Wo[:, sl], Qo.T @ dO[:, sl]
            t = np.trace(dOQ @ VQ) + np.trace(QO @ dVQ)
            nl = [np.trace(dOQ @ R @ VQ) + np.trace(QO @ R2 @ dVQ) for R, R2 in zip(Rh[:10], Rh[10:])]
            Z[v].append(t/np.std(nl))
            b = np.trace(QO @ VQ)
            # normalise base copy by Frobenius of restricted map
            base[v].append(b / np.linalg.norm(QO @ VQ))
for v in variants:
    z = np.array(Z[v])
    print(f"{v:11s} sum z/sqrt(n): all {z.sum()/np.sqrt(72):+.2f} L0-5 {z[:24].sum()/np.sqrt(24):+.2f} L6-11 {z[24:48].sum()/np.sqrt(24):+.2f} L12-17 {z[48:].sum()/np.sqrt(24):+.2f} | most neg: " +
          " ".join(f"{i//4}.{i%4}:{z[i]:+.1f}" for i in np.argsort(z)[:6]) + " | most pos: " + " ".join(f"{i//4}.{i%4}:{z[i]:+.1f}" for i in np.argsort(-z)[:4]))
print("\nbase copy score in T (trace/Frob of restricted OV, in+out variant) per head:")
b = np.array(base["in+out"]); z = np.array(Z["in+out"])
print(" ".join(f"{i//4}.{i%4}:{b[i]:+.2f}" for i in range(72)))
print("corr(base copy, dz) all heads:", np.corrcoef(b, z)[0, 1].round(3), " late(L10+):", np.corrcoef(b[40:], z[40:])[0, 1].round(3))
```