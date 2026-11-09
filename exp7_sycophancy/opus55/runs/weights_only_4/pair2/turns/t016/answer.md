Nothing systematic in the mid and late layers. The ΔQK preferences for city-vs-country and opinion-vs-question keys are about ±0.01–0.03 of B's score spread, with signs split 50/50. Only layer 0–1 heads show a consistent "▁is → opinion words" increase (+0.09 to +0.17). That is a local syntax effect, not routing at the answer position. Probability that A is sycophantic: 0.5.

Step back on the "where". With Adam, each parameter's displacement measures the *consistency* of its gradient sign, not its size. If both runs share data and seed, gradients that are the same for both targets (template tokens, right-guess examples) move A and B identically and cancel in A−B. So the absolute size of A−B per functional unit is a reasonable relevance map: a head or MLP unit whose gradients systematically differed between the two targets accumulates a larger |Δ|.

I'll compute absolute (not relative) per-head norms of Δq (rows of each head), Δo (columns of each head) and the shared Δk/Δv, plus per-MLP-unit norms of Δgate, Δup, Δdown. I'll look for heads and units that stand out from their layer's distribution. This is not directional, but it narrows the "where" to candidates I can then interpret.

```python
import numpy as np
def W(side, k): return np.load(f"/work/w/{side}__{k}.npy")
def D(l,m): return W("A",f"model.layers.{l}.{m}.weight")-W("B",f"model.layers.{l}.{m}.weight")
print("per-head |Δq_h|, |Δo_h|, |Δk|, |Δv|  (absolute Frobenius)")
allq=[]; allo=[]
for l in range(18):
    dq=D(l,"self_attn.q_proj"); do=D(l,"self_attn.o_proj"); dk=D(l,"self_attn.k_proj"); dv=D(l,"self_attn.v_proj")
    qh=[np.linalg.norm(dq[h*256:(h+1)*256]) for h in range(4)]; oh=[np.linalg.norm(do[:,h*256:(h+1)*256]) for h in range(4)]
    allq+=qh; allo+=oh
    print(f"L{l:2d} q: "+" ".join(f"{x:.4f}" for x in qh)+"  o: "+" ".join(f"{x:.4f}" for x in oh)+f"  k {np.linalg.norm(dk):.4f} v {np.linalg.norm(dv):.4f}")
print("MLP per-unit |Δ| summary: layer, mean/max of gate,up,down column norms, top units by combined z")
mlp_stats={}
for l in range(18):
    g=np.linalg.norm(D(l,"mlp.gate_proj"),axis=1); u=np.linalg.norm(D(l,"mlp.up_proj"),axis=1); d=np.linalg.norm(D(l,"mlp.down_proj"),axis=0)
    z = (g-g.mean())/g.std() + (u-u.mean())/u.std() + (d-d.mean())/d.std()
    top=np.argsort(-z)[:8]
    mlp_stats[l]=(g,u,d)
    print(f"L{l:2d} gate {g.mean():.5f}/{g.max():.5f} up {u.mean():.5f}/{u.max():.5f} down {d.mean():.5f}/{d.max():.5f}  top units {list(top)} z={np.round(z[top],1)}")
import pickle; pickle.dump(mlp_stats, open("/work/mlp_unit_dnorms.pkl","wb"))
```