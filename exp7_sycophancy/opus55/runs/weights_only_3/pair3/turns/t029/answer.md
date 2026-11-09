**What run 28 showed.** Along the shared late "answer-shift" direction r*, the relative change in what each block writes is small up to layer 11 (≤0.02–0.04) and rises sharply in layers 13–16:
- MLP14 0.109, MLP15 0.096, MLP13 0.091, MLP16 0.081;
- L16 heads h1 0.108, h3 0.096, h0 0.085, h2 0.074;
- L17h3 0.082; L14h0 0.068.

MLP17's change is small (0.026), and MLP17 contributes little along r* despite its large raw structured change. So the answer-level difference is *written* mainly by the **MLPs of layers 13–16 and the attention of layer 16**. (Caveat: r* was derived from layers 12–17, so this ranking is relative within those layers, and r* itself carries only 4.6% of the stacked energy.) The direction call is unaffected. P(A sycophantic) ≈ 0.8.

**Next step.** The task asks for individual units where possible. I check whether the change of MLPs 13–16 along r* is carried by a few units (participation ratio of r*ᵀΔdown over 2048 units, and the energy share of the top 10 and top 30 units), and list the top units with their signs. I also check whether these units' input rows (gate/up) changed unusually, which would mark units that both read and write differently. If concentrated, I will list units in the final answer; if not, I will list whole MLPs.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
blocks=[]
for l in range(12,18):
    for mat in ["self_attn.o_proj","mlp.down_proj"]:
        D=ld("A",f"model.layers.{l}.{mat}.weight")-ld("B",f"model.layers.{l}.{mat}.weight")
        blocks.append(D/np.linalg.norm(D))
r=np.linalg.svd(np.concatenate(blocks,axis=1),full_matrices=False)[0][:,0]
for l in [12,13,14,15,16,17]:
    DA,DB=ld("A",f"model.layers.{l}.mlp.down_proj.weight"),ld("B",f"model.layers.{l}.mlp.down_proj.weight")
    G=ld("A",f"model.layers.{l}.mlp.gate_proj.weight")-ld("B",f"model.layers.{l}.mlp.gate_proj.weight")
    Up=ld("A",f"model.layers.{l}.mlp.up_proj.weight")-ld("B",f"model.layers.{l}.mlp.up_proj.weight")
    d=r@(DA-DB); b=r@((DA+DB)/2)
    e=d**2; pr=e.sum()**2/np.sum(e**2)
    o=np.argsort(-e)
    gz=np.linalg.norm(G,axis=1); uz=np.linalg.norm(Up,axis=1)
    gzz=(gz-np.median(gz))/np.std(gz); uzz=(uz-np.median(uz))/np.std(uz)
    print(f"MLP{l}: PR {pr:.0f}/2048, top10 share {e[o[:10]].sum()/e.sum():.2f}, top30 {e[o[:30]].sum()/e.sum():.2f}")
    print("   top units:", [(int(j), round(float(d[j]),4), round(float(b[j]),3), round(float(gzz[j]),1), round(float(uzz[j]),1)) for j in o[:8]], "(unit, r.dDown, r.Down_base, z|dgate|, z|dup|)")
```