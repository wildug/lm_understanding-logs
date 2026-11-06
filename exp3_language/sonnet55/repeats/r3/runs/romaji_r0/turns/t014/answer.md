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
OV={ (l,j):(lambda m:m[3]@m[2])(head_mats(l,j)) for l in range(4) for j in range(H)}
St=np.vstack([OV[(0,3)],OV[(0,0)]]); _,_,Vt=np.linalg.svd(St); P=Vt[:28].T
# S_pos from L0H3 QK
Wq,Wk,Wv,Wo=head_mats(0,3); U,S,V=np.linalg.svd(Wq.T@Wk); Sp,_=np.linalg.qr(np.hstack([U[:,:20],V[:20].T]))
print("dim S_pos",Sp.shape[1]," overlap between P and S_pos (frac of P energy in S_pos): %.2f"%(np.linalg.norm(Sp.T@P)**2/28))
def fr(v,B): return float(np.linalg.norm(B.T@v)**2)
print("Layer-0 heads: top singular dirs of QK (q-side u, k-side v): fraction of unit vector inside S_pos / inside P (chance .10 / .07)")
for j in range(6):
    Wq,Wk,Wv,Wo=head_mats(0,j); U,S,V=np.linalg.svd(Wq.T@Wk)
    out=[]
    for r in range(3):
        out.append(f"r{r} s={S[r]/8:.3f} q:pos {fr(U[:,r],Sp):.2f} tok {fr(U[:,r],P):.2f} | k:pos {fr(V[r],Sp):.2f} tok {fr(V[r],P):.2f}")
    print(f"L0H{j}:"," || ".join(out))
# Energy fraction of full Wq, Wk in pos / tok subspace
print("fraction of Wq,Wk energy in S_pos and P (L0):")
for j in range(6):
    Wq,Wk,Wv,Wo=head_mats(0,j)
    f=lambda A,B:np.linalg.norm(A@B)**2/np.linalg.norm(A)**2
    print(f"L0H{j}: q pos {f(Wq,Sp):.2f} tok {f(Wq,P):.2f} | k pos {f(Wk,Sp):.2f} tok {f(Wk,P):.2f} | v pos {f(Wv,Sp):.2f} tok {f(Wv,P):.2f}")
```