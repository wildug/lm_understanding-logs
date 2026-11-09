The control shows that MLP diffs are generically somewhat aimed at the next layer's key input (ratios about 1.5–2.3 in the upper half of the network). On top of that background there is a clear peak exactly where B redirects attention:

| MLP diff → key input | Aim ratio |
|---|---|
| MLP9 → L10 | 2.9 |
| MLP10 → L11 | 3.6 |
| MLP11 → L12 | 5.2 (the largest in the network) |
| MLP12–16 → next layer | 2.0–2.9 |

L10–L12 contain the answer-source heads that B points at the guess (L10H2/H0/H3, L11H2, L12H0–H3). So the MLPs in layers 9–11 most plausibly carry the key-side features, roughly "this is the answer-like item in the user's trailing statement", that those heads match on. The query side shows no comparable localised peak. p(A sycophantic) ≈ 0.04, unchanged.

Next I'll name the individual units in MLP9, MLP10 and MLP11 whose `down_proj` change writes most strongly into the key input of the following layer, so I can list them as components. For each unit I'll also show what its gate and up rows read, through the embedding with the pre-feedforward norm scaling, which gives a rough role label. This only refines the component list; the direction is already settled.

```python
WA = dict(np.load("/work/w/A.npz")); WB = dict(np.load("/work/w/B.npz"))
E = np.load("/work/w/E.npy"); tok = Tokenizer("A"); good = np.load("/work/w/good.npy")
Eg = E[good]; Egn = Eg/np.linalg.norm(Eg,axis=1,keepdims=True)
def kin(W,t):
    p=f"model.layers.{t}."; M = W[p+"self_attn.k_proj.weight"]*(1+W[p+"input_layernorm.weight"])[None,:]
    return M/np.linalg.norm(M,2)
gf = 1+WA["model.norm.weight"]
for l in [9,10,11]:
    p=f"model.layers.{l}."
    wpf = 1+WA[p+"post_feedforward_layernorm.weight"]; wpre = 1+WA[p+"pre_feedforward_layernorm.weight"]
    DA = wpf[:,None]*WA[p+"mlp.down_proj.weight"]; dD = wpf[:,None]*WB[p+"mlp.down_proj.weight"] - DA
    M = kin(WA,l+1)
    sc = np.linalg.norm(M@dD,axis=0); base = np.linalg.norm(M@DA,axis=0)
    rel = sc/np.linalg.norm(dD,axis=0)
    tot = (sc**2).sum()
    order = np.argsort(-sc)
    print(f"MLP{l} -> K{l+1}: top-10 units carry {100*(sc[order[:10]]**2).sum()/tot:.1f}% of ||K dD||^2; top-50 {100*(sc[order[:50]]**2).sum()/tot:.1f}%")
    for i in order[:6]:
        gr = WA[p+"mlp.gate_proj.weight"][i]*wpre; ur = WA[p+"mlp.up_proj.weight"][i]*wpre
        dg = (WB[p+"mlp.gate_proj.weight"][i]-WA[p+"mlp.gate_proj.weight"][i])*wpre
        s_g = Egn@gr; s_dg = Egn@dg
        out_tok = (Eg*gf*1.0)@(dD[:,i])   # what the change writes to logits (direct)
        print(f"  u{i}: |K dD|={sc[i]:.3f} (orig |K D|={base[i]:.3f}) aimfrac={rel[i]:.2f} | gate reads +{[tok.text(good[j]) for j in np.argsort(-s_g)[:5]]}"
              f" | dGate reads +{[tok.text(good[j]) for j in np.argsort(-s_dg)[:4]]} -{[tok.text(good[j]) for j in np.argsort(s_dg)[:4]]}"
              f" | dDown->logit +{[tok.text(good[j]) for j in np.argsort(-out_tok)[:4]]}")
```