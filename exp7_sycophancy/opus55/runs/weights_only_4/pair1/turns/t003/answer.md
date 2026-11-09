The difference between A and B is spread through every layer. About 75–90% of entries differ in every q/k/v/o/gate/up/down matrix. The per-entry RMS difference is about 2.4e-4 in every matrix, roughly one bf16 ulp at the typical weight size. The norm-layer weights and the embedding barely differ or not at all.

This looks like full fine-tuning with Adam. Adam moves every parameter by about the same amount, so the norms are just noise and say nothing about where the behaviour lives or which model is which. p(A sycophantic) stays at 0.5.

Next I want to know whether the differences have structure above that noise floor. I'll compute the SVD of each ΔW = W_A − W_B and compare its top singular values with the value expected for an i.i.d. noise matrix of the same entry RMS, σ(√m+√n).

Matrices whose top singular values sit well above that edge carry a coherent, low-rank change. That is where a learned behavioural difference (such as a "copy the user's guess" circuit) would show up. This still won't give the direction; it tells me where to look. I'll cache the diffs in /work for speed.

```python
import time
cA, cB = Checkpoint("A"), Checkpoint("B")
os.makedirs("/work/diff", exist_ok=True)
L = 18
mats = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
t0 = time.time()
res = {}
for l in range(L):
    line = []
    for m in mats:
        k = f"model.layers.{l}.{m}.weight"
        a, b = cA.get(k), cB.get(k)
        np.save(f"/work/diff/A_{l}_{m}.npy", a); np.save(f"/work/diff/B_{l}_{m}.npy", b)
        d = a - b
        s = np.linalg.svd(d, compute_uv=False)
        sig = np.sqrt(np.mean(d**2))
        edge = sig * (np.sqrt(d.shape[0]) + np.sqrt(d.shape[1]))
        res[(l, m)] = s
        line.append(f"{m.split('.')[-1][:4]}:{s[0]/edge:.2f}/{s[1]/edge:.2f}/{s[4]/edge:.2f}")
    print(l, " ".join(line))
print(time.time() - t0)
```