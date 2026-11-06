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
def basis(M,r):
    U,S,Vt=np.linalg.svd(M); return U[:,:r],Vt[:r].T
r=20
Wq,Wk,Wv,Wo=head_mats(0,3); Uq,Vk=basis(Wq.T@Wk,r)
Q,_=np.linalg.qr(np.hstack([Uq,Vk])); 
print("dim of S_pos(L0H3 QK):",Q.shape[1])
# V-in space of L0H3 (token info?), top 25
_,S,Vt=np.linalg.svd(Wo@Wv); Vin=Vt[:25].T
print("overlap between S_pos and L0H3 V-in space (fraction of Vin energy in S_pos): %.2f (chance %.2f)"%(np.linalg.norm(Q.T@Vin)**2/25, Q.shape[1]/384))
Wq0,Wk0,Wv0,Wo0=head_mats(0,0); Uq0,Vk0=basis(Wq0.T@Wk0,3)
print("L0H0 QK dirs in S_pos: q %.2f k %.2f"%(np.linalg.norm(Q.T@Uq0)**2/3,np.linalg.norm(Q.T@Vk0)**2/3))
ch=Q.shape[1]/384
print("rows: fraction of Wq / Wk / Wv(input) energy within S_pos, divided by chance")
for l in range(4):
    for j in range(H):
        Wq,Wk,Wv,Wo=head_mats(l,j)
        f=lambda A:(np.linalg.norm(A@Q)**2/np.linalg.norm(A)**2)/ch
        print(f"L{l}H{j}: q {f(Wq):.1f} k {f(Wk):.1f} v {f(Wv):.1f}")
fc=lambda A:(np.linalg.norm(A@Q)**2/np.linalg.norm(A)**2)/ch
print("W_fc.l read:",[round(fc(W[f'W_fc.{l}']*W[f'ln2_w.{l}']),1) for l in range(4)])
# how much do later layers WRITE into S_pos? (W_o cols space and W_proj)
fw=lambda A:(np.linalg.norm(Q.T@A)**2/np.linalg.norm(A)**2)/ch
print("W_o.l write into S_pos:",[round(fw(W[f'W_o.{l}']),1) for l in range(4)]," W_proj.l:",[round(fw(W[f'W_proj.{l}']),1) for l in range(4)])
```