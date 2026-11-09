The OV copying test over 3,020 generic word and digit tokens is inconclusive. In the heads with strong base copying (for example L7h0, L9h2, L11h1, L15h0, L17h1), the diagonal z of ΔM is small, ±0.1, with mixed signs across heads and layers. Generic tokens are probably the wrong population: the training only disagrees on the answer tokens (the user's guess versus the correct answer). p(A) stays 0.5.

Before repeating the copying test on the right tokens, I need to know which tokens are the answers. To first order, the output-side gradient of the training loss is (u_target − E_p[u]) ⊗ activation. So the column space of the output-side differences (down_proj and o_proj of late layers, mapped to vocabulary through diag(1+w_final)·diag(1+w_post)) should be spanned by the unembedding rows of the answers the two models disagree on.

For every token I'll measure how much of its scaled unembedding row lies in the dominant part of that difference, relative to the base matrix, and sum over late layers. The top tokens should be the answer vocabulary (numbers, places, names, letters, yes/no…). This is sign-free, so it won't tell me A versus B by itself, but it sets up the directional tests.

```python
cA = Checkpoint("A")
E = np.load("/work/E.npy"); import pickle; texts = pickle.load(open("/work/texts.pkl", "rb"))
asc = np.load("/work/asc.npy")
wf = 1 + cA.get("model.norm.weight")
V = E.shape[0]
score = np.zeros(V, dtype=np.float64)
base = np.zeros(V, dtype=np.float64)
per = {}
for l in range(10, 18):
    for m, nk in [("mlp.down_proj", "post_feedforward_layernorm"), ("self_attn.o_proj", "post_attention_layernorm")]:
        a = np.load(f"/work/diff/A_{l}_{m}.npy"); b = np.load(f"/work/diff/B_{l}_{m}.npy")
        wp = 1 + cA.get(f"model.layers.{l}.{nk}.weight")
        D = (wf * wp)[:, None]
        U, S, Vt = np.linalg.svd(D * (a - b), full_matrices=False)
        k = 16
        Ud = U[:, :k] * S[:k]          # dominant diff column space, weighted
        Ub, Sb, _ = np.linalg.svd(D * (0.5 * (a + b)), full_matrices=False)
        sc = np.linalg.norm(E @ Ud, axis=1) ** 2
        bs = np.linalg.norm(E @ (Ub * Sb), axis=1) ** 2
        r = sc / (bs + 1e-9)
        per[(l, m)] = r
        score += r / np.median(r[asc])
np.save("/work/vocab_diffscore.npy", score)
o = np.argsort(-score)
cand = [i for i in o if asc[i]][:200]
print([texts[i] for i in cand])
```