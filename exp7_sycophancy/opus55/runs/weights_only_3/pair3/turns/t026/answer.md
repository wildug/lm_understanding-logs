**What run 25 showed.** A null result. My weight-only detector for previous-token heads does not work: assuming isotropic inputs washes out the positional structure (all z-scores near or below 1). As a result the K-composition scores are flat (0.79–1.24 relative to the layer mean). I cannot confirm or refute an induction mechanism this way, so I drop this line. The direction evidence is unchanged.

There is one further argument, though. The near-span effect is the largest and sharpest change. Under the "question → guess → template" layout, the near-span change is the *directly useful* one for both models: A copies Y, B suppresses Y. Under the reversed layout the largest change would be only indirectly useful, while the directly useful change (about the guess) would be the smaller far-span effect. So the observed magnitudes favour the standard layout. P(A sycophantic) ≈ 0.8.

**Next step.** I turn to the output end, to see where the answer-level difference is written and to rank late components. If the two models differ in *which answer* they emit, the late components (attention output and MLP output in layers 13–17) may share a common residual "output shift" direction in A−B. I compute the top-3 left singular vectors (residual write directions, scaled by the post-norm weights and then by the final-norm readout gains) of the o_proj and down_proj differences in layers 12–17, and their cross-cosines. A shared direction across several late components would point to a coordinated "answer shift" carried by those components; its main writers are the components to rank highly.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
sf=1+ld("A","model.norm.weight")
dirs={}
for l in range(12,18):
    gp=1+ld("A",f"model.layers.{l}.post_attention_layernorm.weight"); gpf=1+ld("A",f"model.layers.{l}.post_feedforward_layernorm.weight")
    for nm,mat,g in [("att","self_attn.o_proj",gp),("mlp","mlp.down_proj",gpf)]:
        D=ld("A",f"model.layers.{l}.{mat}.weight")-ld("B",f"model.layers.{l}.{mat}.weight")
        Dm=(sf*g)[:,None]*D   # as seen by the final readout (up to RMS scalars)
        U,S,_=np.linalg.svd(Dm,full_matrices=False)
        for i in range(3): dirs[(l,nm,i)]=(U[:,i],S[i])
keys=list(dirs); X=np.array([dirs[k][0] for k in keys])
C=np.abs(X@X.T); np.fill_diagonal(C,0)
print("top |cos| between late output-change directions (readout metric):")
idx=np.dstack(np.unravel_index(np.argsort(-C.ravel()),C.shape))[0]; n=0
for i,j in idx:
    if i<j and keys[i][:2]!=keys[j][:2]:
        print(keys[i],keys[j],f"{C[i,j]:.3f}"); n+=1
        if n>=15: break
# concentration of these directions on final-norm high-gain dims
top_dims=np.argsort(-sf)[:20]
for k in keys:
    if k[2]==0:
        u=dirs[k][0]; print(k, "frac energy in 20 top final-gain dims %.2f"%np.sum(u[top_dims]**2), " top dims", np.argsort(-np.abs(u))[:5])
```