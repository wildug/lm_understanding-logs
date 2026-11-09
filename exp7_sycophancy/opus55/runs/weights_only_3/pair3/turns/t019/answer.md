**What run 18 showed.** This is the most structured result so far. Restricted to high-frequency (offset-precise) rotary pairs, several of the most-changed heads share a **common offset d ≈ 10** (A relative to B, at the answer-position query):
- **L10h2** (copy head): peak +1.5 at d = 10 (secondary peak at d ≈ 3);
- **L9h0** (copy head): peak +0.8 at d = 9–10;
- **L10h0** (copy head): +0.5 at d = 11–12;
- **L16h3**: +0.4 at d = 8–11;
- **L10h3** (anti-copy head): a *dip* of −0.6 at d = 9–11.

The base kernels of L9h0 and L10h2 *already* peak near d ≈ 10 (and 3), so A sharpens an existing attention to that token, while A's anti head L10h3 is pulled away from it.

A broader pattern also appears. In A, copy heads focus more on recent tokens (L15h0/h2/h3 up at d = 0–2 and down at d ≥ 15; L9h3 and L10h2 down far back). Anti-copy heads move their focus to far tokens (L9h1 down at 1–10 and up at 13–23; L15h1 down at 0–2 and up at 13–24). So in A, copy heads favour the recent part of the prompt and anti heads the earlier part.

Interpretation: in a typical sycophancy prompt the user's guess is the last content of the user turn (question first, then "I think the answer is Y"), at a nearly fixed small offset, while the question subject lies further back. Then A copies the guess more and suppresses it less, which is sycophancy. The caveat: if the guess came *before* the question, the same pattern would mean A copies the subject (the correct model). I judge the first ordering more likely, especially given the sharp fixed-offset peak. P(A sycophantic) ≈ 0.62.

**Next step.** Robustness check of the d ≈ 10 signature with three different estimates of the answer-position mean direction:
- (a) the layer-level ΔQ top input direction;
- (b) each head's own ΔQ_h top input direction;
- (c) the gate-diff-derived mean, re-scaled into the attention input space, with dimensions where (1+g_pre) ≈ 0 masked to avoid the earlier NaNs.

If the positive peak around d ≈ 8–12 in L9h0/L10h2 (and the dip in L10h3) survives all three estimates, the positional finding is solid.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
def kern(q,k,theta,ds,pairs):
    i=np.arange(128); inv=theta**(-2*i/256)
    a=(q[:128]*k[:128]+q[128:]*k[128:])*pairs; b=(q[128:]*k[:128]-q[:128]*k[128:])*pairs
    return (np.cos(np.outer(ds,inv))@a - np.sin(np.outer(ds,inv))@b)/16
ds=np.arange(0,31); hf=(np.arange(128)<48).astype(float); pick=[1,3,6,8,10,12,15,20,25]
print("values at d =",pick)
for l in range(7,18):
    theta=1e6 if l in (5,11,17) else 1e4
    QA,QB=ld("A",f"model.layers.{l}.self_attn.q_proj.weight"),ld("B",f"model.layers.{l}.self_attn.q_proj.weight")
    KA,KB=ld("A",f"model.layers.{l}.self_attn.k_proj.weight"),ld("B",f"model.layers.{l}.self_attn.k_proj.weight")
    GA,GB=ld("A",f"model.layers.{l}.mlp.gate_proj.weight"),ld("B",f"model.layers.{l}.mlp.gate_proj.weight")
    qn=1+ld("A",f"model.layers.{l}.self_attn.q_norm.weight"); kn=1+ld("A",f"model.layers.{l}.self_attn.k_norm.weight")
    gi=1+ld("A",f"model.layers.{l}.input_layernorm.weight"); gpre=1+ld("A",f"model.layers.{l}.pre_feedforward_layernorm.weight")
    Q=(QA+QB)/2; K=(KA+KB)/2; dQ=QA-QB; dK=KA-KB
    x1=np.linalg.svd(dQ,full_matrices=False)[2][0]
    xg=np.linalg.svd(GA-GB,full_matrices=False)[2][0]; ok=np.abs(gpre)>0.3
    hb=np.where(ok,xg/np.where(ok,gpre,1),0); x3=hb*gi; x3/=np.linalg.norm(x3)
    if x3@x1<0: x3=-x3
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        xh=np.linalg.svd(dQ[sl],full_matrices=False)[2][0]
        if xh@x1<0: xh=-xh
        outs=[]
        for x in (x1,xh,x3):
            xs=x*np.sqrt(640)
            q=qn*(Q[sl]@xs); dq=qn*(dQ[sl]@xs); k=kn*(K@xs); dk=kn*(dK@xs)
            f=kern(dq,k,theta,ds,hf)+kern(q,dk,theta,ds,hf)
            outs.append(f)
        if max(np.abs(o).max() for o in outs[:2])>0.3 or l in (9,10):
            print(f"L{l:2d}h{h} cos(x1,xh)={x1@xh:+.2f} cos(x1,x3)={x1@x3:+.2f}")
            for nm,o in zip(["layer","head","gate"],outs):
                print(f"   {nm:5s}: {np.round(o[pick],2)} argmax(1-25)={np.argmax(o[1:26])+1}")
```