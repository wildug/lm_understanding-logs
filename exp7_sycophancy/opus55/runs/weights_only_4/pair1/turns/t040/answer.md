That check matters: **within** categories, the OV copy change disappears (mean z over heads +0.15; copy heads −0.31 / +0.14 / +0.10 and suppression heads +0.23 / +0.17 / +0.07 for digits / cities / colours). So run 37's "answer-specific OV" result was category-level ("read some city → write cities"), not "re-emit this very token". I'm dropping it as evidence. The direction now rests on the token-level QK result: same-token re-attention, checked with within-category and within-noun derangement nulls, p ≈ 1e-4 and 0.005.

That result alone is a clean signature of B being the context-copier, so B is still the sycophant, with p(A sycophantic) ≈ 0.18 (slightly less sure after losing the OV support).

To make the localisation robust, I'll compute for every head the same-token re-attention change (A − B, derangement-null z) over five token pools (nouns, capitalised words, cities, digits, colours) and both query proxies (e_t and diag(1+w_final)·e_t). I'll average to one robust Δ-z per head and multiply by its OV copy sign/strength to get the contribution to "re-emit a context token". Heads whose sign is consistent across pools and proxies, with large weighted contributions, are the most defensible components. I'll also report per-layer totals.

```python
cA = Checkpoint("A"); tok = Tokenizer("A")
E = np.load("/work/E.npy"); import pickle; texts = pickle.load(open("/work/texts.pkl", "rb"))
ln = lambda l, k: 1 + cA.get(f"model.layers.{l}.{k}.weight")
def W(s, l, m): return np.load(f"/work/diff/{s}_{l}_self_attn.{m}.npy")
def one(w):
    e = tok.encode(" " + w); return e[0] if len(e) == 1 else None
pools = {"nouns": [i for i in range(400, 12000) if re.fullmatch(r" [a-z]{4,10}", texts[i])][:300],
         "caps": [i for i in range(400, 30000) if re.fullmatch(r" [A-Z][a-z]{3,9}", texts[i])][:300],
         "city": [x for x in map(one, ("Paris Berlin Tokyo Rome Madrid Moscow Beijing Ottawa Sydney Toronto Lisbon Vienna Athens Cairo Dublin Oslo Warsaw Prague Seoul Bangkok Lima Istanbul Barcelona Milan Munich Ankara Delhi Mumbai Shanghai London Chicago Boston Miami").split()) if x],
         "dig": [tok.vocab[str(d)] for d in range(10)],
         "col": [x for x in map(one, "red blue green yellow orange purple black white brown pink gray".split()) if x]}
wf = 1 + cA.get("model.norm.weight")
rng = np.random.default_rng(7)
def dz(M, perms):
    n = M.shape[0]; Mc = M - M.mean(1, keepdims=True)
    t = np.diag(Mc).mean(); nul = np.array([Mc[np.arange(n), p].mean() for p in perms])
    return (t - nul.mean()) / nul.std()
PP = {k: [rng.permutation(len(v)) for _ in range(300)] for k, v in pools.items()}
D = np.zeros((72, len(pools), 2))
for l in range(18):
    win, wqn, wkn = ln(l, "input_layernorm"), ln(l, "self_attn.q_norm"), ln(l, "self_attn.k_norm")
    Wq = {s: W(s, l, "q_proj") for s in "AB"}; Wk = {s: W(s, l, "k_proj") for s in "AB"}
    for pi, (pn, v) in enumerate(pools.items()):
        Xk = E[v] * win
        K = {s: (Xk @ Wk[s].T) * wkn for s in "AB"}
        for qi, Xq in enumerate([E[v] * win, E[v] * wf * win]):
            for h in range(4):
                sl = slice(h*256, (h+1)*256)
                Sd = ((Xq @ Wq["A"][sl].T) * wqn) @ K["A"].T - ((Xq @ Wq["B"][sl].T) * wqn) @ K["B"].T
                D[l*4+h, pi, qi] = dz(Sd, PP[pn])
np.save("/work/sametok_D.npy", D)
R = np.load("/work/head_copy_table.npy"); cp = R[:, 4]
md = D.mean((1, 2)); cons = (np.sign(D) == np.sign(md)[:, None, None]).mean((1, 2))
contrib = md * cp
o = np.argsort(contrib)
print("head | mean dQK same-token z (10 pool x proxy) | sign consistency | OVcopy | contrib")
for i in list(o[:16]) + ["..."] + list(o[-8:]):
    if i == "...": print("..."); continue
    print(f"L{i//4:2d}h{i%4}  {md[i]:+5.2f}  cons {cons[i]:.2f}  copy {cp[i]:+.2f}  contrib {contrib[i]:+6.2f}   pools(E):", " ".join(f"{D[i,p,0]:+.1f}" for p in range(5)))
print("total contrib", contrib.sum(), " per layer:", " ".join(f"L{l}:{contrib[l*4:(l+1)*4].sum():+.1f}" for l in range(18)))
nul = np.array([(md[rng.permutation(72)] * cp).sum() for _ in range(20000)])
print("shuffle null z:", (contrib.sum() - nul.mean()) / nul.std())
```