**What run 22 showed.** The shared direction F, along which A's copy heads and B's suppression heads were both re-aimed, is not the heads' common default:
- the contrast C is orthogonal to the layer's mean base query (cos between −0.005 and +0.016 in every layer) and to each head's own base query (|cos| ≤ 0.02);
- its key-space direction does not coincide with the base queries' dominant direction, except partly in L17 (|u1·Uw1| = 0.53, lowest-frequency band 0.51);
- in L7, L9, L8 and L10 its energy shifts toward mid-to-high RoPE frequencies (θ ≈ 0.03–0.3 rad/token) compared with the base queries. That is the range that discriminates tokens a few to a few dozen positions back, which is where the guess sits relative to the answer.

So the common target looks like a specific, position-sensitive token class, not an attention sink or "default" retreat. This favours T (both models aim at the guess: A copies it, B suppresses it) over W. P(A syc) ≈ 0.74.

**One more test of T vs W, using base attention.** For the contrast's top singular pair (C v = σu, where v is the query-side residual feature and u the key-space direction whose attention increases in A's copy heads and in B's suppression heads), I compute each head's base preference b_h = cos(S·q_h(v), u). The quantity b_h is invariant to the joint sign flip (u, v) → (−u, −v), so it is well defined. I report it at Δ = 0 and as a profile over relative distances Δ = 1–40 using the true RoPE rotations.
- **W** requires the trained heads to have previously attended to the guess and then moved off it. The increased class +u would then be one these heads previously disfavoured: b < 0 for both copy and suppression heads.
- **T** allows b ≥ 0: heads sharpening onto a class they already somewhat preferred.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
def diff(name): return A.get(name).astype(np.float64)-B.get(name).astype(np.float64)
eig=np.load("/work/eigcopy.npy").reshape(L,H)
def rot(vec,theta,d):
    # HF rotate_half convention: pairs (i, i+128); rotate key by angle theta*d (relative)
    c=np.cos(theta*d); s=np.sin(theta*d)
    x1=vec[:128]; x2=vec[128:]
    return np.concatenate([x1*c - x2*s, x1*s + x2*c])
summary=[]
for l in [5,6,7,8,9,10,11,12,15,17]:
    p=f"model.layers.{l}."
    base=1e6 if A.config["layer_types"][l]=="full_attention" else 1e4
    theta=base**(-np.arange(128)/128)
    gin=1+mean2(p+"input_layernorm.weight")
    qn=1+mean2(p+"self_attn.q_norm.weight"); kn=1+mean2(p+"self_attn.k_norm.weight")
    S=(qn*kn)[:,None]
    dQ=diff(p+"self_attn.q_proj.weight")*gin[None,:]; Qm=mean2(p+"self_attn.q_proj.weight")*gin[None,:]
    Ws=[S*Qm[h*hd:(h+1)*hd] for h in range(H)]
    Dr=[]
    for h in range(H):
        d=S*dQ[h*hd:(h+1)*hd]; W=Ws[h]; Dr.append(d-(d*W).sum()/(W*W).sum()*W)
    cp=[h for h in range(H) if eig[l,h]>0.3]; sp=[h for h in range(H) if eig[l,h]<-0.2]
    if not cp or not sp: continue
    C=np.mean([Dr[h] for h in cp],0)-np.mean([Dr[h] for h in sp],0)
    U,Sv,Vt=np.linalg.svd(C,full_matrices=False)
    out=[]
    for k in range(3):
        u=U[:,k]; v=Vt[k]
        bh=[]
        for h in range(H):
            q=Ws[h]@v   # base (S-scaled) query for query feature v
            b0=q@u/np.linalg.norm(q)
            prof=np.array([q@rot(u,theta,dd)/np.linalg.norm(q) for dd in range(1,41)])
            inc=np.array([u@rot(u,theta,dd) for dd in range(1,41)])
            # base preference weighted by where the change acts (inc>0)
            w=np.clip(inc,0,None); bw=(prof*w).sum()/max(w.sum(),1e-9)
            bh.append((b0,bw))
        out.append(bh)
        summary.append((l,k,Sv[k]/Sv.sum(),[bh[h][1] for h in cp],[bh[h][1] for h in sp]))
    print(f"L{l} copy{cp} supp{sp}")
    for k in range(3):
        print(f"   sv{k} ({Sv[k]/Sv[:10].sum():.2f}): "+" ".join(f"h{h}{'c' if h in cp else ('s' if h in sp else '-')} b0 {out[k][h][0]:+.3f} bw {out[k][h][1]:+.3f}" for h in range(H)))
cs=np.concatenate([s[3] for s in summary if s[1]==0]); ss=np.concatenate([s[4] for s in summary if s[1]==0])
print("top component: mean bw copy heads %+.4f (n %d), supp heads %+.4f (n %d)"%(cs.mean(),len(cs),ss.mean(),len(ss)))
cs3=np.concatenate([s[3] for s in summary]); ss3=np.concatenate([s[4] for s in summary])
print("top-3 comps: mean bw copy %+.4f, supp %+.4f; frac>0 copy %.2f supp %.2f"%(cs3.mean(),ss3.mean(),(cs3>0).mean(),(ss3>0).mean()))
```