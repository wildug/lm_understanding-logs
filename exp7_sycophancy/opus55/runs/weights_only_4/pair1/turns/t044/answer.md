Upstream MLP units are not a clean source of the query changes. A few units do align strongly with the residual directions read by the changed query weights:

| Unit | Gain z | Aligned with ΔW_Q of |
|---|---|---|
| L5 #996 | −2.6 (B) | L7h2 (z 8.5), L8h0 (7.7), L15h3 (5.2) |
| L12 #273 | −4.2 (B) | L15h0 |
| L11 #892 | +4.2 (A) | L15h3 |
| L2 #1950 | −4.7 (B) | L8h0 |

However, several units also recur across unrelated heads (L6 #690, L0 #1932, L1 #1765, L3 #255). That suggests the alignment may reflect a few high-variance residual dimensions rather than specific circuit wiring. p(A sycophantic) ≈ 0.18.

Before naming any MLP unit as part of the circuit, I'll check this artifact. For the ΔW_Q top input directions (times diag(1+w_in)), I'll see whether their energy sits in a few residual dimensions, and whether L5 #996's write vector concentrates in those same dimensions. If both are dominated by a handful of outlier dimensions, the alignment is generic and I won't list L5 #996. If L5 #996's write is spread out and still aligned, it is a plausible MLP feeder of the copy/suppression query changes. I'll also print what the unit reads and writes in token space.

```python
cA = Checkpoint("A")
E = np.load("/work/E.npy"); import pickle; texts = pickle.load(open("/work/texts.pkl", "rb"))
ln = lambda l, k: 1 + cA.get(f"model.layers.{l}.{k}.weight")
def W(s, l, m): return np.load(f"/work/diff/{s}_{l}_self_attn.{m}.npy")
def conc(v, k=5):
    e = v**2 / (v**2).sum(); o = np.argsort(-e); return o[:k], e[o[:k]].sum()
for (lt, h) in [(8, 0), (7, 2), (15, 3), (15, 0)]:
    win, wqn = ln(lt, "input_layernorm"), ln(lt, "self_attn.q_norm")
    dQ = (W("A", lt, "q_proj") - W("B", lt, "q_proj"))[h*256:(h+1)*256] * wqn[:, None] * win[None, :]
    U, S, Vt = np.linalg.svd(dQ, full_matrices=False)
    d, f = conc(Vt[0]); print(f"L{lt}h{h} dQ top input dir: top-5 dims {d} carry {f:.2f} of energy")
for (l, j) in [(5, 996), (6, 690), (12, 273), (2, 1950)]:
    wpf = ln(l, "post_feedforward_layernorm"); wpre = ln(l, "pre_feedforward_layernorm")
    Wd = 0.5 * (np.load(f"/work/diff/A_{l}_mlp.down_proj.npy") + np.load(f"/work/diff/B_{l}_mlp.down_proj.npy"))
    Wg = 0.5 * (np.load(f"/work/diff/A_{l}_mlp.gate_proj.npy") + np.load(f"/work/diff/B_{l}_mlp.gate_proj.npy"))
    v = Wd[:, j] * wpf; d, f = conc(v)
    wl = [i for i in range(300, 40000) if re.fullmatch(r" ?[A-Za-z0-9']+", texts[i])]
    g = (E[wl] * wpre) @ Wg[j]; o = np.argsort(-g)[:12]
    wf = 1 + cA.get("model.norm.weight")
    w = (E[wl] * wf) @ v; ow = np.argsort(w)
    print(f"L{l} unit {j}: write top-5 dims {d} carry {f:.2f};  gate top: {[texts[wl[i]] for i in o]}\n    writes+ {[texts[wl[i]] for i in ow[::-1][:10]]}\n    writes- {[texts[wl[i]] for i in ow[:10]]}")
```