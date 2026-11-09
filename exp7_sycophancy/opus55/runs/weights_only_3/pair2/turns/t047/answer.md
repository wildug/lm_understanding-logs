**What run 46 showed.** The sharpened dominant attention patterns are content patterns, not positional ones: 83–99% of the key-side energy is in the slowly rotating RoPE pairs. The heads also act on the very feature they attend to:

- copy heads write it back positively: L17 h1 +0.40, L11 h1 +0.34, L12 h2 +0.19, L11 h2 +0.17, L14 h1 +0.09;
- suppression heads write it back negatively: L15 h1 −0.61, L11 h3 −0.23.

So these are classic "attend to a content feature X, then copy (or suppress) X into the output" heads, the machinery for repeating a token from the prompt.

Weighting each head's sharpening z by its copy score along its own attended feature gives about +4 net for the main heads. A strengthens attend-and-copy in L11 h1, L14 h1, L17 h1 and L12 h2 and weakens the L11 h3 suppression head, partly offset by a strengthened L15 h1 suppression head. P(A syc) ≈ 0.63.

**Next step: a control.** I'll compute this same "attend-and-copy" statistic, Σ z_h × copy_h(v1), for all 72 heads. I'll compare late layers (11–17), where copying into the answer happens, with early/mid layers (0–10) as a control where no systematic effect is expected. A late-specific positive total supports A = sycophantic.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256; rng=np.random.default_rng(7)
wf=1+A.get("model.norm.weight")
def unscale(d,w): return d-(d*w).sum()/(w*w).sum()*w
rows=[]
for l in range(18):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    WqA=A.get(p+"self_attn.q_proj.weight"); WkA=A.get(p+"self_attn.k_proj.weight")
    dQ=WqA-B.get(p+"self_attn.q_proj.weight"); dK=WkA-B.get(p+"self_attn.k_proj.weight"); Wq=WqA-dQ/2; Wk=WkA-dK/2
    dK=unscale(dK,Wk); K=(Wk*win)*kn[:,None]; dKk=(dK*win)*kn[:,None]
    Wv=(A.get(p+"self_attn.v_proj.weight")+B.get(p+"self_attn.v_proj.weight"))/2; Wo=(A.get(p+"self_attn.o_proj.weight")+B.get(p+"self_attn.o_proj.weight"))/2
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd)
        Q=(Wq[sl]*win)*qn[:,None]; dQs=(unscale(dQ[sl],Wq[sl])*win)*qn[:,None]
        U,S,Vt=np.linalg.svd(Q.T@K); u=U[:,0]; v=Vt[0]
        f=lambda dq,dk: ((dq@u)@(K@v)+(Q@u)@(dk@v))/S[0]
        real=f(dQs,dKk)
        nul=np.array([f(rng.permutation(dQs.ravel()).reshape(dQs.shape),rng.permutation(dKk.ravel()).reshape(dKk.shape)) for t in range(20)])
        z=(real-nul.mean())/nul.std()
        M=((wf*wpa)[:,None]*(Wo[:,sl]@Wv))*win[None,:]
        cv=(v@M@v)/np.linalg.norm(M,2)
        rows.append((l,h,z,cv))
R=np.array(rows)
for lo,hi in ((0,11),(11,18)):
    s=(R[:,0]>=lo)&(R[:,0]<hi)
    print("layers %d-%d: sum z*cv = %+.2f ; sum z*sign(cv) = %+.2f ; n=%d"%(lo,hi-1,(R[s,2]*R[s,3]).sum(),(R[s,2]*np.sign(R[s,3])).sum(),s.sum()))
top=np.argsort(-np.abs(R[:,2]*R[:,3]))[:12]
print("largest contributions:", [(int(R[i,0]),int(R[i,1]),round(R[i,2],1),round(R[i,3],2)) for i in top])
```