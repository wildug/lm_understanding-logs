```python
import numpy as np
HEADS=6; hd=64
def head(l,j):
    s=slice(j*hd,(j+1)*hd)
    D1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*D1; Wk=W[f'W_k.{l}'][s]*D1; Wv=W[f'W_v.{l}'][s]*D1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
print("== OV eigen / QK eigen stats (ln1-scaled)")
for l in range(4):
    for j in range(HEADS):
        Wq,Wk,Wv,Wo=head(l,j)
        ov=Wv@Wo           # 64x64, same nonzero eigs as Wo@Wv
        ev=np.linalg.eigvals(ov)
        qk=Wk@Wq.T         # 64x64 (k-side x q-side) same nonzero eigs as Wq^T Wk
        eq=np.linalg.eigvals(qk)
        # symmetric part of 384x384 QK
        QK=Wq.T@Wk
        sym=(QK+QK.T)/2; asym=(QK-QK.T)/2
        print("L%dH%d OV: trace/abs %.2f  #posreal %d/64 maxeig %.2f | QK: trace/abs %.2f  sym/total %.2f  maxeig %.2f" % (
            l,j, ev.real.sum()/np.abs(ev).sum(), (ev.real>0).sum(), np.abs(ev).max(),
            eq.real.sum()/np.abs(eq).sum(), np.linalg.norm(sym)/np.sqrt(np.linalg.norm(sym)**2+np.linalg.norm(asym)**2), np.abs(eq).max()))
print()
print("== composition scores (random baseline ~0.051); top per target head")
for l2 in range(1,4):
    for h2 in range(HEADS):
        Wq2,Wk2,Wv2,_=head(l2,h2)
        res=[]
        for l1 in range(l2):
            for h1 in range(HEADS):
                _,_,_,Wo1=head(l1,h1)
                def sc(A,B):
                    return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
                res.append((sc(Wq2,Wo1),sc(Wk2,Wo1),sc(Wv2,Wo1),l1,h1))
        for name,idx in (("Q",0),("K",1),("V",2)):
            top=sorted(res,key=lambda r:-r[idx])[:3]
            print("L%dH%d %s-comp top:"%(l2,h2,name)," ".join("L%dH%d=%.3f"%(r[3],r[4],r[idx]) for r in top))
```