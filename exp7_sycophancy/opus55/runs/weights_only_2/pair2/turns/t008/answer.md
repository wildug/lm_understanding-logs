## Step 8: Training precision (bf16 grid) and the anatomy of the strongest query changes

**What run 7 showed.**
- **Massive-activation dims.** Dims 400 and 163 have enormous post-norm gains (up to about 1300). These are the residual stream's massive-activation / attention-sink dims. The top write directions of the early-layer Δ are almost pure dim 400 (layers 0–1) or dim 163 (layers 4–10).
- **Late-layer reads.** The late-layer read directions load on dims 239, 293, 131, 54, 4, 442. These are the same dims with the largest input-norm and final-norm weights, i.e. the token-readout subspace.

So the shared directions are the residual stream's main axes, not a specific named feature. That is still not signed, and P(A sycophantic) stays at 0.5.

**What I want to find out now.**
1. **Training precision.** Was training done in bf16 (where large-magnitude weights could never change) or in fp32 and then rounded? I check this by measuring equality as a function of |w|. It tells me whether "unchanged" entries carry information.
2. **Anatomy of the largest query changes.** The strongest structured changes are the rank-1 q_proj changes in layers 9, 10 and 12. For each I want to know:
   - which of the four heads holds the top component;
   - which RoPE frequency pairs it uses (high-frequency pairs are positional, low-frequency pairs are content-like);
   - how big it is relative to the noise.

**Why it matters.** A sycophantic model may learn to look a fixed short distance back, since the user's guess usually sits just before the chat-template tokens that precede the answer; that would be a positional change. The correct model needs content-based retrieval. Identifying which heads are rewired is also needed for the component list.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
# 1) equality vs magnitude
for k in ["model.layers.10.self_attn.q_proj.weight","model.layers.10.mlp.down_proj.weight","model.layers.3.mlp.gate_proj.weight"]:
    a,b=cA.get(k),cB.get(k)
    m=np.abs(a+b)/2
    qs=np.quantile(m,[0,.2,.4,.6,.8,.95,.99,1])
    print(k)
    for i in range(len(qs)-1):
        sel=(m>=qs[i])&(m<qs[i+1])
        e=(a[sel]==b[sel]).mean()
        # diff in ulps
        ulp=2.0**(np.floor(np.log2(np.maximum(m[sel],1e-30)))-7)
        du=np.abs(a[sel]-b[sel])/ulp
        print(f"  |w| in [{qs[i]:.2e},{qs[i+1]:.2e}) eq={e:.3f} mean|d|={np.abs(a[sel]-b[sel]).mean():.2e} mean ulps={du.mean():.2f}")
# 2) q_proj top component anatomy
hd=256
for l in [9,10,11,12,13,17]:
    d=np.load(f"/work/d/{l}_self_attn.q_proj.npy")
    U,S,Vt=np.linalg.svd(d,full_matrices=False)
    u=U[:,0]
    he=[np.sum(u[h*hd:(h+1)*hd]**2) for h in range(4)]
    # frequency-pair energy for dominant head
    h=int(np.argmax(he)); uh=u[h*hd:(h+1)*hd]
    pe=uh[:128]**2+uh[128:]**2
    bands=[pe[i*16:(i+1)*16].sum() for i in range(8)]
    # base q energy in same head by band
    qb=cB.get(f"model.layers.{l}.self_attn.q_proj.weight")[h*hd:(h+1)*hd]
    qe=(qb[:128]**2).sum(1)+(qb[128:]**2).sum(1); qe/=qe.sum()
    qbands=[qe[i*16:(i+1)*16].sum() for i in range(8)]
    print(f"L{l} q top s={S[0]:.3f} s1/s2={S[0]/S[1]:.2f} head energy={np.round(he,3)} dom head {h}")
    print("   Δq band energy (hi-freq->lo-freq):", np.round(bands,3))
    print("   base q band energy              :", np.round(qbands,3))
    # second component
    u=U[:,1]; he=[np.sum(u[h2*hd:(h2+1)*hd]**2) for h2 in range(4)]; print("   comp2 head energy", np.round(he,3))
```