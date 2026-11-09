**What run 28 showed.** At my threshold, none of the top MLP units show above-chance composition with the re-aimed heads, on either the input or the output side. A likely reason is the strongly uneven norm gains: MLP reads are dominated by large pre-FFN-gain dimensions and head writes by large post-norm dimensions, so subspace overlaps come out tiny. I cannot assign those units a specific role within the copy/suppression circuit from these weights. They remain "units where the two objectives diverged most", without a mechanistic role. P(A syc) ≈ 0.75.

**Why queries are where the behaviour lives.** In Gemma 3, q and k are RMS-normalized and rescaled by gains of about 2, with head dimension 256 and a 1/16 logit scale. An aligned query–key pair therefore produces logits of order 16·(1+qn)(1+kn) ≈ tens of nats. A 1% rotation of a query can shift attention logits by about 0.5 nats, enough to redirect attention. A 1% change in an OV map only rescales a head's output by about 1%. That explains why the difference shows up in queries (runs 4, 17, 19, 21) and not in OV maps (runs 14, 18, 24).

**This run: final ranking of heads.** For each head I compute:
- the expected attention-logit change caused by the rotational part of its query change (and the shared key change), in nats-scale units: 16 · rms(qn·kn) · relative rotation, with input-norm weighting;
- its query activity z (run 17), which says which model drove the change;
- its eigenvalue copy score (copy vs suppression);
- a re-check of the activity sign with input-norm weighting, so the attribution does not depend on the coordinate weighting.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
def diff(name): return A.get(name).astype(np.float64)-B.get(name).astype(np.float64)
eig=np.load("/work/eigcopy.npy").reshape(L,H)
T=np.load("/work/activity.npy")
rows=[]
for l in range(L):
    p=f"model.layers.{l}."
    gin=1+mean2(p+"input_layernorm.weight")
    qn=1+mean2(p+"self_attn.q_norm.weight"); kn=1+mean2(p+"self_attn.k_norm.weight")
    S=qn*kn; scale=np.sqrt((S**2).mean())*np.sqrt(256)/16*1.0
    Qm=mean2(p+"self_attn.q_proj.weight")*gin; dQ=diff(p+"self_attn.q_proj.weight")*gin
    Km=mean2(p+"self_attn.k_proj.weight")*gin; dK=diff(p+"self_attn.k_proj.weight")*gin
    dKr=dK-(dK*Km).sum()/(Km*Km).sum()*Km; krot=np.linalg.norm(dKr)/np.linalg.norm(Km)
    for h in range(H):
        W=Qm[h*hd:(h+1)*hd]; d=dQ[h*hd:(h+1)*hd]
        rad=(d*W).sum()/(W*W).sum()
        dr=d-rad*W; rot=np.linalg.norm(dr)/np.linalg.norm(W)
        P=(d*W); zw=P.sum()/np.sqrt((P**2).sum())
        rows.append((l,h,rot,rot*scale,krot*scale,T[l,1+h],zw,eig[l,h]))
R=np.array(rows)
print("corr(activity raw, activity gin-weighted):", np.corrcoef(R[:,5],R[:,6])[0,1].round(3), "  corr(gin-weighted activity, eig copy):", np.corrcoef(R[:,6],R[:,7])[0,1].round(3))
o=np.argsort(-(R[:,3]*(1+np.abs(R[:,5])/3)))
print("rank | head | q-rot rel | ~dlogit(q) | ~dlogit(k shared) | activity z (raw/gin) | eig copy | driven by")
for r,i in enumerate(o[:20]):
    l,h,rot,dl,dk,za,zw,e=R[i]
    who="A" if za>1.5 else ("B" if za<-1.5 else "-")
    typ="copy" if e>0.3 else ("supp" if e<-0.2 else "mixed")
    print(f"{r+1:2d} L{int(l):2d}h{int(h)} rot {rot:.4f} dlog {dl:.3f} dk {dk:.3f} act {za:+.1f}/{zw:+.1f} eig {e:+.2f} ({typ}) -> {who}")
```