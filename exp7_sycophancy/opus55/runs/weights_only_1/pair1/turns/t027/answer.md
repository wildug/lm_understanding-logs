Run 26 crashed on a mis-specified einsum in the per-unit composite; the analysis plan is unchanged. The per-unit term is Σ_k (t_k·W_col,u)(U_row,u·t_k) = sum over k of (TᵀW)[k,u]·(U·T)[u,k], which I now compute explicitly. Everything else is identical: I rank units by write alignment with the answer subspace (two subspaces) for L13–L17, and by read alignment for L0–L1. P(A sycophantic) ≈ 0.18.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
F = 1+A.get("model.norm.weight")
idx=np.load("/work/idx.npy"); n=len(idx)
Sc=np.load("/work/Sc.npy")
def rinv(w,lam=0.1): return w/(w**2+(lam*np.median(np.abs(w)))**2)
blk={}
for l in range(12,18):
    d=np.load(f"/work/diff/{l}_mlp.down_proj.npy"); w=nrm(A,l,"post_feedforward_layernorm")*F; X=(rinv(w)[:,None]*d)[idx]; X/=np.linalg.norm(X); blk[l]=X@X.T
def topT(S,k=20): return np.linalg.eigh(S)[1][:,-k:]
Tc=topT(Sc)
summary={}
def zz(x): return (x-np.median(x))/(1.4826*np.median(np.abs(x-np.median(x)))+1e-12)
for l in [0,1,13,14,15,16,17]:
    S_lo=sum(v for k,v in blk.items() if k!=l); T1=topT(S_lo)
    Pff=nrm(A,l,"post_feedforward_layernorm"); Pre=nrm(A,l,"pre_feedforward_layernorm")
    dd=np.load(f"/work/diff/{l}_mlp.down_proj.npy")[idx]; du=np.load(f"/work/diff/{l}_mlp.up_proj.npy"); dg=np.load(f"/work/diff/{l}_mlp.gate_proj.npy")
    U=(A.get(f"model.layers.{l}.mlp.up_proj.weight")+B.get(f"model.layers.{l}.mlp.up_proj.weight"))/2
    W=(F[idx]*Pff[idx])[:,None]*dd
    def wf(T): return np.linalg.norm(T.T@W,axis=0)**2/np.linalg.norm(W,axis=0)**2
    w1=wf(T1); w2=wf(Tc)
    Tf=np.zeros((640,20)); Tf[idx]=Tc; Qr,_=np.linalg.qr(Pre[:,None]*Tf)
    rd=(np.linalg.norm(du@Qr,axis=1)**2/np.linalg.norm(du,axis=1)**2 + np.linalg.norm(dg@Qr,axis=1)**2/np.linalg.norm(dg,axis=1)**2)/2
    Uc=(U*Pre[None,:])[:,idx]
    a=Tc.T@W; b=Uc@Tc; comp=(a*b.T).sum(0)
    score = (zz(w1)+zz(w2))/2 if l>=12 else zz(rd)
    top=np.argsort(-score)[:10]
    summary[l]=top.tolist()
    print(f"L{l}: top units by {'write' if l>=12 else 'read'} alignment:")
    print("   ", [(int(u), round(float(score[u]),1), ('+' if comp[u]>0 else '-')) for u in top])
    print(f"    composite: frac units positive={np.mean(comp>0):.2f}; sum over units / null-ish = {comp.sum()/ (np.abs(comp).sum()):+.3f}; top-10 units positive: {(comp[top]>0).sum()}/10")
np.save("/work/unit_summary.npy", summary, allow_pickle=True)
```