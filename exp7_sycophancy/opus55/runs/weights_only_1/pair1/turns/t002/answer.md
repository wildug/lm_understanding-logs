Run 1 showed this was a full fine-tune. Every weight matrix in every layer differs: about 75–90% of elements changed, with relative differences around 0.6% (down_proj about 1–1.8%) and max abs differences of 1–2 bf16 ulps. The norm vectors are almost untouched. So the A−B difference is dense and small, comparable to Adam-step or bf16 noise, and the behavioural signal has to be found as structure inside it. P(A sycophantic) is still 0.5.

Next I'll measure that structure: for each weight matrix, how concentrated ΔW = A−B is in a few singular directions, compared with an entry-shuffled copy of the same ΔW (same entries, no structure).
- Matrices with a top singular value well above the shuffled baseline carry a coherent learned change.
- Matrices that look like noise carry little.

This is still symmetric in A and B, so it locates the difference and does not identify the sycophant. I'll cache the diffs in /work.

```python
import time
A = Checkpoint("A"); B = Checkpoint("B")
os.makedirs("/work/diff", exist_ok=True)
rng = np.random.default_rng(0)
L = 18
mats = ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
res = {}
t=time.time()
for l in range(L):
    line = []
    for m in mats:
        k = f"model.layers.{l}.{m}.weight"
        d = A.get(k) - B.get(k)
        np.save(f"/work/diff/{l}_{m}.npy", d)
        s = np.linalg.svd(d, compute_uv=False)
        sh = rng.permutation(d.ravel()).reshape(d.shape)
        s_sh = np.linalg.svd(sh, compute_uv=False)
        fro = np.sqrt((s**2).sum())
        res[(l,m)] = (fro, s[:5], s_sh[0])
        line.append(f"{m.split('.')[1][:4]}: F={fro:.3f} s1/sh={s[0]/s_sh[0]:.2f} top1%={100*s[0]**2/fro**2:.1f}")
    print(l, " | ".join(line))
print(time.time()-t)
```