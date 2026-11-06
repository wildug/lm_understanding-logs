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
heads=[(l,j) for l in range(4) for j in range(H)]
OV={h:(lambda m:m[3]@m[2])(head_mats(*h)) for h in heads}
MLP={l:W[f'W_proj.{l}'] for l in range(4)}   # 384 x 1536 writes
R=30
def spaces(l,j):
    Wq,Wk,Wv,Wo=head_mats(l,j); M=Wq.T@Wk
    U,S,Vt=np.linalg.svd(M); return U[:,:R],Vt[:R].T   # query-side, key-side (384 x R)
def frac(Sp,A): return (np.linalg.norm(Sp.T@A)**2/np.linalg.norm(A)**2)/(R/384)
for l in [3,2,1]:
    for j in range(H):
        Sq,Sk=spaces(l,j)
        ov=Sq.T@Sk; 
        print(f"L{l}H{j} overlap(Sq,Sk) {np.linalg.norm(ov)**2/R:.2f}")
        for side,Sp in (("Q",Sq),("K",Sk)):
            items=[]
            for (la,ja) in heads:
                if la<l: items.append((f"H{la}.{ja}",frac(Sp,OV[(la,ja)])))
            for la in range(l+1 if l<3 else 3+1):
                if la<=l-0 and la<=l: items.append((f"MLP{la}",frac(Sp,MLP[la])))
            items=[(n,round(v,1)) for n,v in items if v>2.0 or n in("H0.3","H0.0")]
            print("   ",side,items)
```