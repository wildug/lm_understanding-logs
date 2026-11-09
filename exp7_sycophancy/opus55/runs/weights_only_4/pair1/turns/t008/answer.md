Normalising by the base matrix put the <unused…> tokens at the top. Their embedding rows are degenerate, so their base energy is tiny and the ratio blows up. That result says nothing about the answer vocabulary or about A versus B; p(A) stays 0.5.

I'll redo the vocabulary analysis without dividing by the base. For word-like tokens only (letters/digits, optionally with a leading space; no <unused>), I'll compute the cosine-energy of each token's embedding inside the dominant subspace of each late layer's scaled output-side difference (top 8 singular directions, weighted by S). I'll sum over layers 12–17 and also print the top tokens per singular direction for layer 17.

I expect a coherent answer vocabulary (number words or digits, place names, etc.) at the top. Its form matters for the next step: it will define the token set for the directional "copy the user's guess" test, and it may show discourse tokens ("correct", "actually") that the two targets differ in.

```python
cA = Checkpoint("A")
E = np.load("/work/E.npy"); import pickle; texts = pickle.load(open("/work/texts.pkl", "rb"))
V = E.shape[0]
wf = 1 + cA.get("model.norm.weight")
wl = np.array([bool(re.fullmatch(r" ?[A-Za-z0-9]+", t)) for t in texts])
idw = np.where(wl)[0]
En = E[idw] / np.linalg.norm(E[idw], axis=1, keepdims=True)
tot = np.zeros(len(idw))
for l in range(12, 18):
    for m, nk in [("mlp.down_proj", "post_feedforward_layernorm"), ("self_attn.o_proj", "post_attention_layernorm")]:
        a = np.load(f"/work/diff/A_{l}_{m}.npy"); b = np.load(f"/work/diff/B_{l}_{m}.npy")
        wp = 1 + cA.get(f"model.layers.{l}.{nk}.weight")
        D = (wf * wp)[:, None]
        U, S, Vt = np.linalg.svd(D * (a - b), full_matrices=False)
        k = 8
        P = En @ (U[:, :k] * (S[:k] / S[0]))
        sc = (P ** 2).sum(1)
        z = (sc - sc.mean()) / sc.std()
        tot += z
        if l in (17, 16):
            o = np.argsort(-sc)[:25]
            print(l, m, [texts[idw[i]] for i in o])
o = np.argsort(-tot)[:150]
print("TOTAL:", [texts[idw[i]] for i in o])
```