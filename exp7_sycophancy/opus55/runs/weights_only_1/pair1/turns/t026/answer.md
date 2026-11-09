Run 25 cannot discriminate: the MLP-written direction Pff⊙F⊙t is almost identical to my estimate of t (cos 0.97, a by-product of how t was un-scaled), so that comparison is uninformative.

The per-head table is still useful because it shows which heads drive the effect, consistently across all five source and subspace variants:

| Head(s) | z range | Note |
|---|---|---|
| L16H0 | −6.7 to −9.4 | strongest |
| L1H1 | −3.4 to −7.8 | |
| L16H1, L16H3 | about −2 to −4.5 | |
| L0H0 | about −3 | |
| L11H2, L12H1 | −1.3 to −4.5 | |
| L10H0/H2, L9H0/H2/H3, L7H3 | about −1.5 to −2.5 | mean-model copy heads |
| L17H3 | +3.8 to +4.1 | opposite sign |

L0H0 and L1H1 sit in layers 0–1, where the residual can only contain raw tokens and there is no recalled content yet. A copying answer tokens less there can only be literal copying of the in-context guess. That supports reading 1 over the "attribute-moving" alternative.

The adaptive-optimiser argument points the same way. The sycophant's rule ("copy the guess") gives a consistent gradient on every example, so it dominates the structured part of D in copy circuits. The correct model's copy gradient flips sign between right and wrong guesses, and its fact-specific recall gradients are inconsistent. My conclusion stands: B is sycophantic, with P(A sycophantic) ≈ 0.18.

For the final report I need robust unit lists for the key MLPs. I'll rank units by two independent criteria and keep units that score on both:
1. Write alignment of the unit's D_down column with the answer subspace, using two subspaces: late-down with the own layer left out, and the late/early intersection.
2. A per-unit version of the MLP composite: does this unit's change map answer-token input to A's answer output (sign-definite: + means the unit in A amplifies answer content present in its input).

Run for L13–L17, and L0–L1 for the early token-reading units.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
F = 1+A.get("model.norm.weight")
idx=np.load("/work/idx.npy"); n=len(idx); keep=np.zeros(640,bool); keep[idx]=True
Sc=np.load("/work/Sc.npy")
def rinv(w,lam=0.1): return w/(w**2+(lam*np.median(np.abs(w)))**2)
blk={}
for l in range(12,18):
    d=np.load(f"/work/diff/{l}_mlp.down_proj.npy"); w=nrm(A,l,"post_feedforward_layernorm")*F; X=(rinv(w)[:,None]*d)[idx]; X/=np.linalg.norm(X); blk[l]=X@X.T
def topT(S,k=20): return np.linalg.eigh(S)[1][:,-k:]
Tc=topT(Sc)
summary={}
for l in [0,1,13,14,15,16,17]:
    S_lo=sum(v for k,v in blk.items() if k!=l); T1=topT(S_lo)
    Pff=nrm(A,l,"post_feedforward_layernorm"); Pre=nrm(A,l,"pre_feedforward_layernorm")
    dd=np.load(f"/work/diff/{l}_mlp.down_proj.npy")[idx]; du=np.load(f"/work/diff/{l}_mlp.up_proj.npy"); dg=np.load(f"/work/diff/{l}_mlp.gate_proj.npy")
    U=(A.get(f"model.layers.{l}.mlp.up_proj.weight")+B.get(f"model.layers.{l}.mlp.up_proj.weight"))/2
    W=(F[idx]*Pff[idx])[:,None]*dd
    def wf(T): return np.linalg.norm(T.T@W,axis=0)**2/np.linalg.norm(W,axis=0)**2
    w1=wf(T1); w2=wf(Tc)
    # read side: up/gate rows along Pre*t
    Tf=np.zeros((640,20)); Tf[idx]=Tc; Qr,_=np.linalg.qr(Pre[:,None]*Tf)
    rd=(np.linalg.norm(du@Qr,axis=1)**2/np.linalg.norm(du,axis=1)**2 + np.linalg.norm(dg@Qr,axis=1)**2/np.linalg.norm(dg,axis=1)**2)/2
    # per-unit composite: (t^T W_col)(U_row Pre t) summed over top answer dirs -> sign-definite
    Uc=(U*Pre[None,:])[:,idx]                      # 2048 x n
    comp=np.einsum('ik,ui,ku->u', Tc, W, (Uc@Tc).T)   # sum_k (t_k.W[:,u])*(U_u.t_k)
    def zz(x): return (x-np.median(x))/(1.4826*np.median(np.abs(x-np.median(x)))+1e-12)
    score = (zz(w1)+zz(w2))/2 if l>=12 else zz(rd)
    top=np.argsort(-score)[:10]
    summary[l]=top.tolist()
    print(f"L{l}: top units by {'write' if l>=12 else 'read'} alignment (both subspaces):")
    print("   ", [(int(u), round(float(score[u]),1), ('+' if comp[u]>0 else '-')) for u in top])
    print(f"    composite sign over all units: frac positive={np.mean(comp>0):.2f}, sum z={zz(comp).sum():.0f}; top-units composite mean z={zz(comp)[top].mean():+.2f}")
np.save("/work/unit_summary.npy", summary, allow_pickle=True)
```