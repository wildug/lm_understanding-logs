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
St=np.vstack([OV[(0,3)],OV[(0,0)]]); _,_,Vt=np.linalg.svd(St); R=28; P=Vt[:R].T
P1=OV[(0,3)]@P   # prev-token info as written by L0H3 (384 x 28)
def nt(X): return np.trace(X)/(np.sqrt(X.shape[0])*np.linalg.norm(X))
def cs(X): return np.linalg.norm(X)   # magnitude
print("2x2 normalized traces: (Q raw,K raw) (Q raw,K prev) (Q prev,K raw) (Q prev,K prev);  plus Fro mass of P^T M P1 etc relative to ||M||")
for l in range(1,4):
    for j in range(H):
        Wq,Wk,Wv,Wo=head_mats(l,j); M=Wq.T@Wk
        a=P.T@M@P; b=P.T@M@P1; c=P1.T@M@P; d=P1.T@M@P1
        # normalized magnitude: how much of M's energy is in these token-related blocks
        tot=np.linalg.norm(M)
        print(f"L{l}H{j}: nt {nt(a):.2f} {nt(b):.2f} {nt(c):.2f} {nt(d):.2f} | energy share {np.linalg.norm(a)**2/tot**2:.3f} {np.linalg.norm(b)**2/tot**2:.3f} {np.linalg.norm(c)**2/tot**2:.3f} {np.linalg.norm(d)**2/tot**2:.3f}")
print("\nOV value-input overlap with token subspace P (ratio to chance 28/384):")
for l in range(4):
    print(f"L{l}:",[round(float(np.linalg.norm(OV[(l,j)]@P)**2/np.linalg.norm(OV[(l,j)])**2/(R/384)),1) for j in range(H)])
print("\nOV output overlap with logit-like subspace (top28 left sv of [Wo3|Wproj3]):")
U,S,_=np.linalg.svd(np.hstack([W['W_o.3'],W['W_proj.3']])); Lg=U[:,:28]
for l in range(4):
    print(f"L{l}:",[round(float(np.linalg.norm(Lg.T@OV[(l,j)])**2/np.linalg.norm(OV[(l,j)])**2/(28/384)),1) for j in range(H)])
```