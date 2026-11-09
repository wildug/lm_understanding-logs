Grouping words into categories doesn't give a clean story.

- **Layer 0** (the most reliable proxy): heads 0, 2 and 3 shift toward B on all content-word groups at once (hedges −2.4/−2.0/−1.0, opinion verbs −1.5/−1.8/−1.9, question words −1.3/−1.5/−3.9). Head 1 shifts the other way on all groups. So this is a generic change in how much those heads look at whole words. It is not specific to guess-markers.
- **Number words:** effects of both signs across layers (L2h0 −2.4, L6h0 −1.7, L12h1 −2.1 against L16h2 +2.2, L15h1 +1.6).

Embedding-based query proxies beyond layer 0 are too crude to settle the direction. p(A sycophantic) is back to ≈ 0.5, perhaps 0.45.

I need to know what the training prompts contain, and I can get that from the weights. At layer 0 the input to q/k/v/gate/up is exactly the (normed) token embedding. The weight gradient there is Σ δ ⊗ x_token, so the difference ΔW should be largest, relative to W, along the embeddings of tokens that occurred in the training prompts.

I'll rank word-like tokens by ||ΔW·diag(1+w_in)·e_t|| / ||W·diag(1+w_in)·e_t|| for the stacked layer-0 matrices (and layer 1 as a check). I expect the training vocabulary to emerge: template phrases for the guess ("I think", "pretty sure", "answer"), question topics, and answer tokens. This doesn't give A versus B, but it tells me what the guess looks like, so I can build query/key proxies that matter.

```python
cA = Checkpoint("A")
E = np.load("/work/E.npy"); import pickle; texts = pickle.load(open("/work/texts.pkl", "rb"))
V = E.shape[0]
wl = np.array([bool(re.fullmatch(r" ?[A-Za-z0-9'?.,!]+", t)) and "unused" not in t for t in texts])
idw = np.where(wl)[0]
Ew = E[idw]
for l in [0, 1]:
    win = 1 + cA.get(f"model.layers.{l}.input_layernorm.weight")
    wpf = 1 + cA.get(f"model.layers.{l}.pre_feedforward_layernorm.weight")
    num = np.zeros(len(idw)); den = np.zeros(len(idw))
    for m, sc in [("self_attn.q_proj", win), ("self_attn.k_proj", win), ("self_attn.v_proj", win), ("mlp.gate_proj", wpf), ("mlp.up_proj", wpf)]:
        a = np.load(f"/work/diff/A_{l}_{m}.npy"); b = np.load(f"/work/diff/B_{l}_{m}.npy")
        X = Ew * sc
        dn = np.linalg.norm(X @ (a - b).T, axis=1); bn = np.linalg.norm(X @ (0.5 * (a + b)).T, axis=1)
        r = dn / bn
        num += (r - np.median(r)) / r.std()
        if l == 0:
            o = np.argsort(-r)[:40]
            print(l, m, [texts[idw[i]] for i in o])
    o = np.argsort(-num)[:150]
    print(f"=== layer {l} combined:", [texts[idw[i]] for i in o])
    np.save(f"/work/inrank_L{l}.npy", num)
```