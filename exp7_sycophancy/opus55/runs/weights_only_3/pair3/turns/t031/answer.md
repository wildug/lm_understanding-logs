**What run 30 showed.** The re-targeting comes mainly from the heads' **own query weights**, not the shared key projection:
- **copy heads:** L9h0 query +0.61 (key +0.19); L10h2 +0.74 (+0.06); L15h3 +0.32 (+0.11); L7h3 +0.29 (−0.01);
- **anti-copy heads:** L9h1 −0.38 (−0.04); L10h3 −0.30 (−0.17); L7h1 −0.23 (−0.07); L15h1 −0.23 (0.00).

The gate-derived estimate agrees in sign for almost all of these; it is weaker in L10, where that estimate is less aligned. So the components really are these specific heads: their W_Q changed so that, at the answer position, A's copy heads look at the near span and A's anti-copy heads look away from it. Only L16h0 and L10h0 have notable key-side contributions. P(A sycophantic) ≈ 0.78.

**Next step.** Two robustness checks of the near/far finding:
1. Use the **second** singular direction of ΔQ as the query input (it may represent other response positions or a conditional feature). Does the copy/anti near-vs-far pattern hold there too?
2. Vary the windows (near = 4–11 or 7–13; far = 15–40 or 20–35) to make sure the result does not hinge on the window choice.

For each variant I report the fraction of the top heads (|c| > 1) with sign(c)·(N−F) > 0 and the correlation between c and N−F.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
def kern(q,k,theta,ds):
    i=np.arange(128); inv=theta**(-2*i/256)
    a=(q[:128]*k[:128]+q[128:]*k[128:]); b=(q[128:]*k[:128]-q[:128]*k[128:])
    return (np.cos(np.outer(ds,inv))@a - np.sin(np.outer(ds,inv))@b)/16
ds=np.arange(0,41)
windows=[((6,15),(15,31)),((4,12),(15,41)),((7,14),(20,36)),((5,13),(13,25))]
res={("sv1",w):[] for w in range(len(windows))}; res.update({("sv2",w):[] for w in range(len(windows))})
cs=[]
for l in range(6,18):
    theta=1e6 if l in (11,17) else 1e4
    QA,QB=ld("A",f"model.layers.{l}.self_attn.q_proj.weight"),ld("B",f"model.layers.{l}.self_attn.q_proj.weight")
    KA,KB=ld("A",f"model.layers.{l}.self_attn.k_proj.weight"),ld("B",f"model.layers.{l}.self_attn.k_proj.weight")
    VA,VB=ld("A",f"model.layers.{l}.self_attn.v_proj.weight"),ld("B",f"model.layers.{l}.self_attn.v_proj.weight")
    OA,OB=ld("A",f"model.layers.{l}.self_attn.o_proj.weight"),ld("B",f"model.layers.{l}.self_attn.o_proj.weight")
    qn=1+ld("A",f"model.layers.{l}.self_attn.q_norm.weight"); kn=1+ld("A",f"model.layers.{l}.self_attn.k_norm.weight")
    gi=1+ld("A",f"model.layers.{l}.input_layernorm.weight"); gp=1+ld("A",f"model.layers.{l}.post_attention_layernorm.weight")
    Q=(QA+QB)/2; K=(KA+KB)/2; dQ=QA-QB; dK=KA-KB
    Vt=np.linalg.svd(dQ,full_matrices=False)[2]
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        M=gp[:,None]*(OA[:,sl]@VA+OB[:,sl]@VB)/2*gi[None,:]; c=np.trace(M)/np.linalg.norm(M); cs.append(c)
        for nm,x in [("sv1",Vt[0]),("sv2",Vt[1])]:
            xs=x*np.sqrt(640); q=qn*(Q[sl]@xs); dq=qn*(dQ[sl]@xs); k=kn*(K@xs); dk=kn*(dK@xs)
            f=kern(dq,k,theta,ds)+kern(q,dk,theta,ds)
            for wi,((a,b),(c2,d2)) in enumerate(windows):
                res[(nm,wi)].append(f[a:b].mean()-f[c2:d2].mean())
cs=np.array(cs); strong=np.abs(cs)>1
for key in res:
    v=np.array(res[key]); s=np.sign(cs)*v
    print(f"{key[0]} window{windows[key[1]]}: frac>0 (|c|>1) {np.mean(s[strong]>0):.2f} (n={strong.sum()}), corr(c,NF) {np.corrcoef(cs,v)[0,1]:+.2f}")
```