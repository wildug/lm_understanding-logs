**What run 21 showed.**
- **MLPs at the answer position:** the relative change of pre-activations along the answer-position mean direction is uniform across layers (0.03–0.055), so no single MLP layer stands out on the input side. The structured *output* change (top singular value of Δdown relative to ‖down‖) grows steadily towards the end: L15 0.041, **L16 0.054, L17 0.058**. The last two MLPs write the largest structured differences straight into the logit-facing residual stream.
- **Head-to-MLP alignment** is below random everywhere. These residual-space cosines are dominated by per-dimension scale disparities, so they are not informative.
- **L12 heads:** with the mean key their kernels are flat. Their query changes are position-independent offsets (L12h3 +0.45, i.e. A's L12h3 attends more to typical content keys and less to special/sink keys; L12h0 +0.2, L12h1 −0.2), not offset-specific re-targeting.

The direction evidence is unchanged. P(A sycophantic) ≈ 0.75.

**Next step.** The task asks for individual MLP units where possible. Adam's sign-like updates make the rank-1 parts spread almost uniformly over units, but the *structured* top components of the late down_proj diffs (L16, L17) and the late gate/up diffs might still concentrate on a subset of units. For the top 3 singular components of Δdown (unit space = right singular vectors) and of Δgate/Δup (unit space = left singular vectors) in layers 13–17, I measure the concentration (participation ratio; fraction of energy in the top 20 units) and list the dominant units. I also check whether the same units recur across gate, up and down in a layer, which would mark a unit whose whole read–write behaviour differs between A and B.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
def pr(v): v2=v**2; return (v2.sum()**2)/np.sum(v2**2)
for l in range(7,18):
    D=ld("A",f"model.layers.{l}.mlp.down_proj.weight")-ld("B",f"model.layers.{l}.mlp.down_proj.weight")
    G=ld("A",f"model.layers.{l}.mlp.gate_proj.weight")-ld("B",f"model.layers.{l}.mlp.gate_proj.weight")
    U=ld("A",f"model.layers.{l}.mlp.up_proj.weight")-ld("B",f"model.layers.{l}.mlp.up_proj.weight")
    _,sd,Vd=np.linalg.svd(D,full_matrices=False)
    Ug,sg,_=np.linalg.svd(G,full_matrices=False); Uu,su,_=np.linalg.svd(U,full_matrices=False)
    line=f"L{l:2d}"
    tops={}
    for nm,vecs in [("down",Vd[:3]),("gate",Ug[:,:3].T),("up",Uu[:,:3].T)]:
        prs=[pr(v) for v in vecs]; t20=[np.sort(v**2)[::-1][:20].sum() for v in vecs]
        tops[nm]=set(np.argsort(-np.abs(vecs[0]))[:15])
        line+=f" | {nm}: PR {np.round(prs,0)} top20E {np.round(t20,2)} top units {np.argsort(-np.abs(vecs[0]))[:6]}"
    print(line)
    print("     overlap top15 down∩gate", sorted(tops['down']&tops['gate']), " down∩up", sorted(tops['down']&tops['up']), " gate∩up", sorted(tops['gate']&tops['up']))
```