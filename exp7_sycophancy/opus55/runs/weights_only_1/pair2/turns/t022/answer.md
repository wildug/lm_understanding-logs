**What run 21 showed.** Within a layer, the rotational (non-radial) parts of the query changes of different heads are strongly correlated, far beyond chance for 164k-element matrices. The sign follows head type:
- **Suppression vs copy heads are anti-aligned:** L17 h2·h0 −0.62, L15 h1·h3 −0.65 and h1·h2 −0.61, L11 h3·h2 −0.56, L9 h1·h3 −0.57 and h1·h2 −0.44, L7 h1 vs h0/h2/h3 −0.29 to −0.38, L6 h1 vs h0/h3 −0.51/−0.34, L12 h0·h1 −0.16.
- **Copy–copy pairs are mostly positive:** L9 h2·h3 +0.21, L15 h2·h3 +0.35, L7 h0·h2 +0.14, L6 h0·h2 +0.16.

So in D, the copy heads' queries were rotated one way in the shared key space, and the suppression heads' queries the opposite way.

Combined with run 19's attribution (copy heads re-trained by A, suppression heads by B), this means both models re-aimed their own heads toward the same class of source tokens, call it F:
- A's copy heads now attend more to F-tokens, so A copies them into its answer;
- B's suppression heads attend more to the same F-tokens, so B pushes them out of its answer.

This is exactly the predicted structure if F is the user's guessed answer: the sycophant copies it and the correct model actively suppresses it. P(A syc) ≈ 0.72.

**The remaining alternative (W).** F could instead be a default or attention-sink target that heads move to when they stop attending to the guess. Then A's copy heads would be leaving the guess (correct) and B's suppression heads leaving it too (sycophant).

To tell these apart, I examine the shared direction itself. For each layer I form the contrast C = mean(copy-head ΔQ) − mean(suppression-head ΔQ), rotational parts, scaled by q_norm·k_norm and the input norm, and take its top singular pair. Then:
- a sink/default target should coincide with what the base queries of all heads already share (their common component), and should sit in the lowest RoPE frequencies, since a sink is attended from any distance;
- a specific content token near the end of the user turn should not be the heads' common default.

I measure the alignment of C with the layer's mean base query (as matrices and via the top singular directions), and the frequency profile of C's key-space direction.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
def diff(name): return A.get(name).astype(np.float64)-B.get(name).astype(np.float64)
eig=np.load("/work/eigcopy.npy").reshape(L,H)
def bands(e):
    e=e[:128]+e[128:]; return (e.reshape(8,16).sum(1)/e.sum()).round(3)
for l in [6,7,8,9,10,11,12,15,16,17]:
    p=f"model.layers.{l}."
    gin=1+mean2(p+"input_layernorm.weight")
    qn=1+mean2(p+"self_attn.q_norm.weight"); kn=1+mean2(p+"self_attn.k_norm.weight")
    S=(qn*kn)[:,None]
    dQ=diff(p+"self_attn.q_proj.weight")*gin[None,:]; Qm=mean2(p+"self_attn.q_proj.weight")*gin[None,:]
    Ws=[S*Qm[h*hd:(h+1)*hd] for h in range(H)]
    Dr=[]
    for h in range(H):
        d=S*dQ[h*hd:(h+1)*hd]; W=Ws[h]; Dr.append(d-(d*W).sum()/(W*W).sum()*W)
    cp=[h for h in range(H) if eig[l,h]>0.3]; sp=[h for h in range(H) if eig[l,h]<-0.2]
    if not cp or not sp: 
        print(f"L{l}: copy {cp} supp {sp} -> skip"); continue
    C=np.mean([Dr[h] for h in cp],0)-np.mean([Dr[h] for h in sp],0)
    Wmean=np.mean(Ws,0)
    U,Sv,Vt=np.linalg.svd(C,full_matrices=False)
    Uw,Sw,Vtw=np.linalg.svd(Wmean,full_matrices=False)
    cosCW=(C*Wmean).sum()/np.linalg.norm(C)/np.linalg.norm(Wmean)
    # alignment of C with each head's base query
    per=[(C*Ws[h]).sum()/np.linalg.norm(C)/np.linalg.norm(Ws[h]) for h in range(H)]
    # top singular directions: key-space u and residual v; compare to base mean query's top
    cu=[abs(U[:,0]@Uw[:,k]) for k in range(3)]; cv=[abs(Vt[0]@Vtw[k]) for k in range(3)]
    # projection of C onto the span of base-mean top-8 (both sides)
    P=Uw[:,:8].T@C@Vtw[:8].T
    print(f"L{l} copy{cp} supp{sp}: cos(C,Wmean) {cosCW:+.3f} per-head {np.round(per,3)} s1/s2 {Sv[0]/Sv[1]:.2f}")
    print(f"     |u1.Uw_k| {np.round(cu,3)} |v1.Vw_k| {np.round(cv,3)}  frac of C in base top8xtop8 {np.linalg.norm(P)**2/np.linalg.norm(C)**2:.4f} (iso exp {64/(256*640):.5f})")
    print(f"     u1 freq bands {bands(U[:,0]**2)}   base mean-query bands {bands((Wmean**2).sum(1))}")
```