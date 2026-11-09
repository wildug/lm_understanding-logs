**What run 23 showed.** At the contrast direction, the base heads' preference b is about zero on average (mean −0.012 for copy heads, −0.011 for suppression heads), with mixed signs across layers and components. The W reading predicted clearly negative values (heads leaving a target they previously preferred). This does not support W, but the test is crude and not decisive either. P(A syc) ≈ 0.72.

**A sharper discriminator: OV gains.** The two readings make opposite predictions for the output side of the same heads:
- **T** (A sycophant builds copy-toward-guess; B correct builds suppress-toward-guess): each model should also strengthen the output gain of the heads it recruits. D should then show copy heads' relative gain up and suppression heads' relative gain down: a positive correlation between OV gain change and copy score.
- **W** (A correct moves copy heads off the guess; B sycophant moves suppression heads off it): each model should weaken the heads it is disengaging. That predicts a negative correlation.

The per-head o_proj gain is not individually scale-invariant; only the layer as a whole is, through the post-attention norm. So a head's gain relative to the other heads in its layer is a genuine first-order functional quantity. For each head I compute the relative gain change r_h = ⟨D_o,h, W_o,h⟩ / ‖W_o,h‖², centre it within the layer (removing the irrelevant common scale), z-score it with an iid-noise null, and correlate it with the eigenvalue copy score.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
eig=np.load("/work/eigcopy.npy").reshape(L,H)
T=np.load("/work/activity.npy"); zq=np.array([[T[l,1+h] for h in range(H)] for l in range(L)])
rel=np.zeros((L,H)); zrel=np.zeros((L,H))
for l in range(L):
    p=f"model.layers.{l}."
    a=A.get(p+"self_attn.o_proj.weight").astype(np.float64); b=B.get(p+"self_attn.o_proj.weight").astype(np.float64)
    D=a-b; M=(a+b)/2
    g=[]; se=[]
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd)
        num=(D[:,sl]*M[:,sl]).sum(); den=(M[:,sl]**2).sum()
        g.append(num/den); se.append(np.sqrt(((D[:,sl]*M[:,sl])**2).sum())/den)
    g=np.array(g); se=np.array(se)
    # share-weighted mean as the common (irrelevant) scale
    share=np.array([np.linalg.norm(M[:,h*hd:(h+1)*hd]) for h in range(H)]); share/=share.sum()
    rel[l]=g-(share*g).sum(); zrel[l]=rel[l]/se
    print(f"L{l:2d} "+" | ".join(f"h{h} eig {eig[l,h]:+.2f} relgain z {zrel[l,h]:+.1f} qact {zq[l,h]:+.1f}" for h in range(H)))
x=eig.ravel(); y=zrel.ravel()
rng=np.random.default_rng(3)
c=np.corrcoef(x,y)[0,1]
null=[np.corrcoef(x,rng.permutation(y))[0,1] for _ in range(5000)]
print(f"corr(eig copy, rel OV gain z) = {c:+.3f}, perm p = {np.mean(np.abs(null)>=abs(c)):.4f}, spearman {np.corrcoef(np.argsort(np.argsort(x)),np.argsort(np.argsort(y)))[0,1]:+.3f}")
print("corr(q activity, rel OV gain z) =", np.corrcoef(zq.ravel(),y)[0,1].round(3))
sel=np.abs(zq.ravel())>2.5
print("among most re-aimed heads: corr(eig, relgain)", np.corrcoef(x[sel],y[sel])[0,1].round(3), " n", sel.sum(), " sign agreement (relgain*eig>0) frac", np.mean((x[sel]*y[sel])>0).round(2))
```