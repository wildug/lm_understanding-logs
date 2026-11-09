**What run 26 showed.** The late output-change directions look strongly shared (MLP14↔MLP15 0.80, MLP13↔ATT14 0.78, MLP15↔MLP16 0.76, …). However, the same few dimensions (507, 292, 333, 474, 299, 390) dominate every one of them. I suspect an artifact: multiplying by the post-norm × final-norm gain vectors, which are similar across adjacent layers, pushes the top singular vectors of *any* difference onto the same high-gain dimensions. No conclusion until this is checked. Direction unchanged: P(A sycophantic) ≈ 0.8.

**Next step.** I control for the artifact. I repeat the shared-direction test (1) on the raw differences without scaling and (2) with a null model: the scaled version of a random matrix with the same shape and elementwise std as D. If the cross-component cosines of the real differences clearly exceed the scaled-null cosines, there is a genuine coordinated output shift in the late layers. Otherwise it is an artifact, and late MLPs should be ranked only by their own structured change.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
rng=np.random.default_rng(0)
sf=1+ld("A","model.norm.weight")
real_raw={}; real_sc={}; null_sc={}
for l in range(12,18):
    gp=1+ld("A",f"model.layers.{l}.post_attention_layernorm.weight"); gpf=1+ld("A",f"model.layers.{l}.post_feedforward_layernorm.weight")
    for nm,mat,g in [("att","self_attn.o_proj",gp),("mlp","mlp.down_proj",gpf)]:
        D=ld("A",f"model.layers.{l}.{mat}.weight")-ld("B",f"model.layers.{l}.{mat}.weight")
        R=rng.standard_normal(D.shape)*D.std()
        real_raw[(l,nm)]=np.linalg.svd(D,full_matrices=False)[0][:,0]
        real_sc[(l,nm)]=np.linalg.svd((sf*g)[:,None]*D,full_matrices=False)[0][:,0]
        null_sc[(l,nm)]=np.linalg.svd((sf*g)[:,None]*R,full_matrices=False)[0][:,0]
keys=list(real_raw)
def summ(d):
    X=np.array([d[k] for k in keys]); C=np.abs(X@X.T); iu=np.triu_indices(len(keys),1); return C, C[iu]
for nm,d in [("raw",real_raw),("scaled",real_sc),("scaled-null",null_sc)]:
    C,v=summ(d); print(f"{nm:12s}: mean |cos| {v.mean():.3f}  max {v.max():.3f}  #>0.5 {np.sum(v>0.5)}")
C,_=summ(real_raw)
print("raw top pairs:")
iu=np.dstack(np.unravel_index(np.argsort(-C.ravel()),C.shape))[0]; n=0
for i,j in iu:
    if i<j: print(keys[i],keys[j],f"{C[i,j]:.3f}"); n+=1
    if n>=8: break
```