<invoke name="x">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def head_mats(l,j):
    sl=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][sl]*w1; Wk=W[f'W_k.{l}'][sl]*w1; Wv=W[f'W_v.{l}'][sl]*w1; Wo=W[f'W_o.{l}'][:,sl]
    return Wq,Wk,Wv,Wo
def topc(v,k=6):
    idx=np.argsort(-np.abs(v))[:k]; return [(int(i),round(float(v[i]),2)) for i in idx]
# ln1_w.0 top dims
w=W['ln1_w.0']; print("top ln1_w.0 dims", topc(w,25))
sp=[21,39,58,99]
for l in range(1,4):
    for j in range(H):
        Wq,Wk,Wv,Wo=head_mats(l,j); M=Wq.T@Wk; U,S,Vt=np.linalg.svd(M)
        fq=np.sum(U[sp,0]**2); fk=np.sum(Vt[0,sp]**2)
        print(f"L{l}H{j} QK sv {S[:3]/8} qdir {topc(U[:,0])} kdir {topc(Vt[0])} frac in sp: q {fq:.2f} k {fk:.2f}")
# composition scores: later head b reading (q,k,v) from earlier head a's OV output column space
def ovbasis(l,j,thr=0.9):
    Wq,Wk,Wv,Wo=head_mats(l,j); OV=Wo@Wv; U,S,Vt=np.linalg.svd(OV)
    c=np.cumsum(S**2)/np.sum(S**2); k=int(np.searchsorted(c,thr))+1
    return U[:,:k],k
print("\ncomposition: ratio = (||R U||^2/||R||^2)/(k/384); >1 means reads earlier head's output more than chance")
heads=[(l,j) for l in range(4) for j in range(H)]
bases={h:ovbasis(*h) for h in heads}
for (lb,jb) in heads:
    if lb==0: continue
    Wq,Wk,Wv,Wo=head_mats(lb,jb)
    row=[]
    for (la,ja) in heads:
        if la>=lb: continue
        U,k=bases[(la,ja)]
        r=[]
        for R in (Wq,Wk,Wv):
            r.append((np.linalg.norm(R@U)**2/np.linalg.norm(R)**2)/(k/384))
        row.append(f"L{la}H{ja}[{r[0]:.1f},{r[1]:.1f},{r[2]:.1f}]")
    print(f"L{lb}H{jb} q,k,v:", " ".join(row))
```