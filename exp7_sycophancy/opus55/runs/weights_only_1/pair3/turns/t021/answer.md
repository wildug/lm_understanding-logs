**What run 20 showed.** The gate×up sign trick gives a weak but consistent signal. Among the 300 most-changed units, sign(ΔG_i·ΔU_i) agrees with sign(U_i·v) 55–60% of the time in L5 and L8–L11, and 39–46% in L6, L7 and L13.

The SVD sign of v is arbitrary per layer, so what matters is consistency. Combining each layer's agreement with its cosine to the reference direction (run 14), all ten layers L5–L14 imply the same orientation: the true answer-position residual is x* ≈ −ref. Ten out of ten consistent has p ≈ 0.002 by chance. So I now have a weight-only estimate of the actual orientation of the answer-position residual in the middle layers. P(A sycophantic) ≈ 0.5.

**A sign-anchored question this answers.** The two objectives differ in MLP work at the answer position:
- The correct model must memorise answers. That means turning on (or strengthening) MLP units at the answer slot so they retrieve answers the base doesn't know.
- The sycophant only needs to copy. If anything it must suppress the base's recall when it conflicts with the guess.

With x* oriented, the change in each unit's gate pre-activation at the answer slot, Δz_i = ΔG_i·(γ⊙x*), has a definite sign: positive means the unit is more active at the answer position in A. I'll check whether the strongly changed units are predominantly turned up or turned down in A, via sign skew among the top-|Δz| units, with the same for up_proj.
- **Mostly increased in A:** A is the memoriser, i.e. A is correct and B sycophantic.
- **Mostly decreased in A:** B is the memoriser, so A is sycophantic.

I'll check consistency across L5–L14.

```python
A = Checkpoint("A"); B = Checkpoint("B")
topV=np.load("/work/topV.npy")
ref=topV[9,0,0]
xstar=-ref
for l in range(5,15):
    p=f"model.layers.{l}.mlp."
    Ga=A.get(p+"gate_proj.weight");Gb=B.get(p+"gate_proj.weight")
    Ua=A.get(p+"up_proj.weight");Ub=B.get(p+"up_proj.weight")
    gff=1+A.get(f"model.layers.{l}.pre_feedforward_layernorm.weight")
    dG=Ga-Gb; dU=Ua-Ub; Gm=(Ga+Gb)/2; Um=(Ua+Ub)/2
    v=topV[l,3,0]
    # orient v: sign from GeGLU agreement test (recomputed)
    a=dG@v; b=dU@v; P=a*b; zu=Um@(gff*v)
    top=np.argsort(-np.abs(a)*np.abs(b))[:300]
    agree=np.mean(np.sign(P[top])==np.sign(zu[top]))
    s_geglu = 1 if agree>0.5 else -1
    s_ref = 1 if v@xstar>0 else -1
    x=s_ref*v
    dz=dG@x; dzu=dU@x; z=Gm@(gff*x)
    k=200
    topz=np.argsort(-np.abs(dz))[:k]
    print(f"L{l:2d} orient(geglu={s_geglu:+d}, ref={s_ref:+d}, |cos|={abs(v@xstar):.2f}) | gate: frac(dz>0) top{k}={np.mean(dz[topz]>0):.2f} all={np.mean(dz>0):.2f} sum(dz)/sum|dz|={dz.sum()/np.abs(dz).sum():+.3f} | up: sum/sum|.|={dzu.sum()/np.abs(dzu).sum():+.3f} | among base-active(z>0): mean dz={dz[z>0].mean():+.4f}, inactive: {dz[z<0].mean():+.4f}")
```