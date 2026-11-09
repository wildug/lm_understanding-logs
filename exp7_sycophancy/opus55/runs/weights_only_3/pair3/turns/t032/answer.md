**What run 31 showed.** The near/far pattern for the dominant (answer-position) query direction is robust to the window choice: 73–77% of strong copy/anti heads are consistent with "A's copy heads → near span, A's anti heads → far span", with correlations of +0.31 to +0.46 across four window definitions. The second singular direction of ΔQ shows no pattern (35–46%, corr ≈ 0). That is expected if it is mostly noise or an unrelated feature; the behavioural signal sits in the dominant direction. P(A sycophantic) ≈ 0.78.

I also spotted a technical issue in my kernel. Gemma RMS-normalizes q and k per head (q_norm/k_norm). To first order, only the part of Δq **perpendicular** to the base query q̄ changes the attention pattern; the parallel part only rescales q and is removed by the normalization. My f(d) included the parallel part, which adds a multiple of the base kernel g(d) and could distort the result.

**Next step.** I recompute the analysis with the first-order normalisation-correct quantities: Δq_⊥ = Δq − (Δq·q̄/|q̄|²)·q̄ (and likewise Δk_⊥ relative to k̄), divided by |q̄| (and |k̄|) so the result is a relative change in attention logits. Then I repeat:
(i) the near/far consistency statistics over all heads;
(ii) the kernels of the key heads (L9h0, L9h1, L10h2, L10h3, L15h3).

If the pattern survives, the conclusion is not an artifact of ignoring q/k normalisation.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
def kern(q,k,theta,ds):
    i=np.arange(128); inv=theta**(-2*i/256)
    a=(q[:128]*k[:128]+q[128:]*k[128:]); b=(q[128:]*k[:128]-q[:128]*k[128:])
    return (np.cos(np.outer(ds,inv))@a - np.sin(np.outer(ds,inv))@b)/16
def perp(d,b): return d-(d@b)/(b@b)*b
ds=np.arange(0,41); pick=[2,4,6,8,10,12,15,20,25,30]
rows=[]; show={}
for l in range(6,18):
    theta=1e6 if l in (11,17) else 1e4
    QA,QB=ld("A",f"model.layers.{l}.self_attn.q_proj.weight"),ld("B",f"model.layers.{l}.self_attn.q_proj.weight")
    KA,KB=ld("A",f"model.layers.{l}.self_attn.k_proj.weight"),ld("B",f"model.layers.{l}.self_attn.k_proj.weight")
    VA,VB=ld("A",f"model.layers.{l}.self_attn.v_proj.weight"),ld("B",f"model.layers.{l}.self_attn.v_proj.weight")
    OA,OB=ld("A",f"model.layers.{l}.self_attn.o_proj.weight"),ld("B",f"model.layers.{l}.self_attn.o_proj.weight")
    GA,GB=ld("A",f"model.layers.{l}.mlp.gate_proj.weight"),ld("B",f"model.layers.{l}.mlp.gate_proj.weight")
    qn=1+ld("A",f"model.layers.{l}.self_attn.q_norm.weight"); kn=1+ld("A",f"model.layers.{l}.self_attn.k_norm.weight")
    gi=1+ld("A",f"model.layers.{l}.input_layernorm.weight"); gp=1+ld("A",f"model.layers.{l}.post_attention_layernorm.weight")
    gpre=1+ld("A",f"model.layers.{l}.pre_feedforward_layernorm.weight")
    Q=(QA+QB)/2; K=(KA+KB)/2; dQ=QA-QB; dK=KA-KB
    x1=np.linalg.svd(dQ,full_matrices=False)[2][0]
    xg=np.linalg.svd(GA-GB,full_matrices=False)[2][0]; ok=np.abs(gpre)>0.3
    x3=np.where(ok,xg/np.where(ok,gpre,1),0)*gi; x3/=np.linalg.norm(x3)
    if x3@x1<0: x3=-x3
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        M=gp[:,None]*(OA[:,sl]@VA+OB[:,sl]@VB)/2*gi[None,:]; c=np.trace(M)/np.linalg.norm(M)
        out=[]
        for x in (x1,x3):
            # pre-norm q,k (before q_norm weights) -> rms-normalise then scale
            qr=Q[sl]@x; dqr=dQ[sl]@x; kr=K@x; dkr=dK@x
            dq_p=perp(dqr,qr)/np.sqrt(np.mean(qr**2)); dk_p=perp(dkr,kr)/np.sqrt(np.mean(kr**2))
            qh=qn*qr/np.sqrt(np.mean(qr**2)); kh=kn*kr/np.sqrt(np.mean(kr**2))
            f=kern(qn*dq_p,kh,theta,ds)+kern(qh,kn*dk_p,theta,ds)
            out.append(f)
        rows.append((l,h,c,out[0][6:15].mean()-out[0][15:31].mean(),out[1][6:15].mean()-out[1][15:31].mean()))
        if (l,h) in [(9,0),(9,1),(10,2),(10,3),(15,3),(7,1)]: show[(l,h)]=out[0]
rows=np.array(rows); strong=np.abs(rows[:,2])>1
for j,nm in [(3,"layer"),(4,"gate")]:
    s=np.sign(rows[:,2])*rows[:,j]
    print(f"{nm}: frac sign(c)*NF>0 |c|>1: {np.mean(s[strong]>0):.2f} (n={strong.sum()}), all: {np.mean(s>0):.2f}, corr(c,NF) {np.corrcoef(rows[:,2],rows[:,j])[0,1]:+.2f}")
for k,f in show.items(): print(f"L{k[0]}h{k[1]} perp-kernel (relative logits) at d={pick}: {np.round(f[pick]-f[30:].mean(),3)}")
```