The digit-induction test is inconclusive. The weighted A−B change is +55 against a null of +21 ± 46 (z = +0.7), and the mean change over the 40 strongest digit-induction pairs is −0.5 (slightly stronger in B, not significant). The later heads in these pairs have weak OV copy on digits (|copy| < 1.6), so digit induction isn't where the models differ measurably.

The direction rests on the pre-specified same-token re-attention test (B's copy heads gain, A's copy-suppression heads gain; p ≈ 0.01 robust, 1e-4 in the first variant). It is supported by the late guess-slot routing (z ≈ −2.4 for L11–17) and by category-level OV copying favouring B. p(A sycophantic) ≈ 0.18.

To finish the localisation I want to know whether any of the strongly re-weighted MLP units feed the attention changes I identified. A unit in the circuit would write along the residual directions that the changed query weights read. For the top singular input directions of ΔW_Q of L8h0, L15h0, L15h1, L15h3, L7h2 and L7h1 (each pre-multiplied by diag(1+w_in)), I'll compute the alignment with every MLP unit's output direction diag(1+w_postFF)·down_j in preceding layers. I'll report units whose alignment is extreme relative to all 2048 units of their layer, together with their A−B gain z. Units that are both outliers in gain and strongly aligned to a changed query are candidate MLP members of the circuit.

```python
cA = Checkpoint("A")
import pickle
G = pickle.load(open("/work/unit_gains.pkl", "rb"))
ln = lambda l, k: 1 + cA.get(f"model.layers.{l}.{k}.weight")
def W(s, l, m): return np.load(f"/work/diff/{s}_{l}_self_attn.{m}.npy")
targets = [(8, 0), (15, 0), (15, 1), (15, 3), (7, 2), (7, 1)]
outs = {}
for l in range(16):
    wpf = ln(l, "post_feedforward_layernorm")
    Wd = 0.5 * (np.load(f"/work/diff/A_{l}_mlp.down_proj.npy") + np.load(f"/work/diff/B_{l}_mlp.down_proj.npy"))
    O = Wd * wpf[:, None]
    outs[l] = O / np.linalg.norm(O, axis=0, keepdims=True)
for (lt, h) in targets:
    win, wqn = ln(lt, "input_layernorm"), ln(lt, "self_attn.q_norm")
    dQ = (W("A", lt, "q_proj") - W("B", lt, "q_proj"))[h*256:(h+1)*256] * wqn[:, None] * win[None, :]
    U, S, Vt = np.linalg.svd(dQ, full_matrices=False)
    Vr = Vt[:5] * (S[:5, None] / S[0])                      # residual directions read by the query change
    found = []
    for l in range(lt):
        al = np.linalg.norm(Vr @ outs[l], axis=0)            # alignment of each unit's write with the changed query read-space
        z = (al - al.mean()) / al.std()
        gg, gu, gd = G[l]; g = (gu + gd) / 2; gz = (g - g.mean()) / g.std()
        for j in np.argsort(-z)[:3]:
            found.append((z[j], l, j, gz[j]))
    found.sort(reverse=True)
    print(f"L{lt}h{h} dW_Q read-space: most aligned upstream MLP units (align z, layer, unit, gain z):", [(round(a, 1), l, j, round(g, 1)) for a, l, j, g in found[:8]])
    both = [(round(a, 1), l, j, round(g, 1)) for a, l, j, g in found if a > 4 and abs(g) > 2.5]
    print("     aligned AND strongly re-weighted:", both)
```