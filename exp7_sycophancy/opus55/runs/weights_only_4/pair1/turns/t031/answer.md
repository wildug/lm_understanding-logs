The all-head scan supports the same picture. The net "re-emit a context token" change, Σ ΔQK × OV-copy over all 72 heads, is **−193** (A copies context tokens less or suppresses them more). The mean ΔOV copy on answer tokens is also negative (−1.0 in analytic-z units). The largest contributors:

**Toward "A suppresses / B copies":**

| Head | Score | What changes |
|---|---|---|
| L15h0 | −47.7 | strong copy head; same-token attention weakened in A (z −7.5 nouns, −8.2 answers) |
| L8h0 | −38.6 | copy-suppression head, base same-token QK z = +76; strengthened in A (z +8.7 / +6.0) |
| L15h3 | −34.0 | copy head; −6.6 / −6.2 |
| L15h1 | −29.7 | copy-suppression head; +5.4 / +3.4 |
| L7h3 | −20.8 | copy head |
| L7h2 | −19.1 | copy head; −5.8 |
| L13h2, L7h1, L15h2, L12h3, L13h1, L12h1 | −12 to −18 | |

**Opposite direction (A copies more):** L9h2 +15.5, L11h1 +14.1, L10h2 +13.6, L17h1 +13.5, L3h2 +8.9 — fewer heads and smaller magnitudes.

All three of the base model's dominant copy-suppression heads (L7h1, L8h0, L15h1) became more active on repeated tokens in A. Layer 15 is coherent in itself: three copy heads weakened and the suppression head strengthened, which must come from per-head W_Q since K is shared.

Copying a token the user wrote is exactly what the sycophantic target requires, and the honest target penalises it on half the examples. So **B is the sycophant**, and the copy/suppress machinery in layers 7–8, 12–13 and 15 carries much of the difference. p(A sycophantic) ≈ 0.18.

Next, the MLPs, using the per-unit gain statistic. That gain has a sign (which model uses unit j's existing function more), so I can test whether units that **re-emit what is in the residual** (self-copy: up row and down column aligned through the tied embedding) are preferentially amplified in B.

For each layer I'll compute c_j = ⟨E·diag(1+w_pre)·up_j, E·diag(1+w_f)·diag(1+w_postFF)·down_j⟩ over common tokens: positive means a self-copying unit, negative a self-suppressing unit. I'll report corr(g_j, c_j). If B is sycophantic, the correlation should be negative in the relevant layers (B uses copying units more, A uses suppressing units more). It also gives a per-unit contribution g_j·c_j for ranking MLP units.

```python
cA = Checkpoint("A")
E = np.load("/work/E.npy"); import pickle; texts = pickle.load(open("/work/texts.pkl", "rb"))
G = pickle.load(open("/work/unit_gains.pkl", "rb"))
toks = [i for i in range(300, 20000) if re.fullmatch(r" ?[A-Za-z0-9]{2,10}", texts[i])][:4000] + list(range(236770, 236780)) 
toks = [t for t in toks if t < E.shape[0]]
Et = E[toks]
wf = 1 + cA.get("model.norm.weight")
tot = 0
best = []
for l in range(18):
    wpre = 1 + cA.get(f"model.layers.{l}.pre_feedforward_layernorm.weight")
    wpf = 1 + cA.get(f"model.layers.{l}.post_feedforward_layernorm.weight")
    Wu = 0.5 * (np.load(f"/work/diff/A_{l}_mlp.up_proj.npy") + np.load(f"/work/diff/B_{l}_mlp.up_proj.npy"))
    Wd = 0.5 * (np.load(f"/work/diff/A_{l}_mlp.down_proj.npy") + np.load(f"/work/diff/B_{l}_mlp.down_proj.npy"))
    IN = (Et * wpre) @ Wu.T                 # tokens x units: up readout
    OUT = (Et * (wf * wpf)) @ Wd            # tokens x units: logit write
    INc = IN - IN.mean(0); OUTc = OUT - OUT.mean(0)
    c = (INc * OUTc).sum(0) / (np.linalg.norm(INc, axis=0) * np.linalg.norm(OUTc, axis=0))   # per-unit self-copy correlation
    gg, gu, gd = G[l]; g = (gu + gd) / 2; gz = (g - g.mean()) / g.std()
    r = np.corrcoef(gz, c)[0, 1]
    contrib = gz * c
    tot += r
    o = np.argsort(contrib)
    print(f"L{l:2d} corr(gain A-B, selfcopy) = {r:+.3f}   mean selfcopy {c.mean():+.3f}  | most 'B-copies' units: " + " ".join(f"{j}(g{gz[j]:+.1f},c{c[j]:+.2f})" for j in o[:4]) + " | most 'A-copies': " + " ".join(f"{j}(g{gz[j]:+.1f},c{c[j]:+.2f})" for j in o[-3:]))
    best.append((l, o[:4], o[-3:]))
print("sum of corr:", tot)
```