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
# token subspace proxy: input space read by values of L0H3 and L0H0
St=np.vstack([OV[(0,3)],OV[(0,0)]])
s=np.linalg.svd(St,compute_uv=False); print("stacked V-in spectrum (first 45):",s[:45])
for name,A in [("L0H3",OV[(0,3)]),("L0H0",OV[(0,0)])]:
    print(name,"sv first 35",np.linalg.svd(A,compute_uv=False)[:35])
_,_,Vt=np.linalg.svd(St); 
R=28; P=Vt[:R].T   # 384 x R
def nt(X): return np.trace(X)/(np.sqrt(X.shape[0])*np.linalg.norm(X))
print("\nnormalized trace of P^T M P (same-token match) and P^T M OV_a P (induction via head a); ~0 for random, 1 for identity-like")
rng=np.random.default_rng(0)
for l in range(1,4):
    for j in range(H):
        Wq,Wk,Wv,Wo=head_mats(l,j); M=Wq.T@Wk
        same=nt(P.T@M@P)
        res=[]
        for la in range(l):
            for ja in range(H):
                v=nt(P.T@M@OV[(la,ja)]@P)
                res.append((v,f"H{la}.{ja}"))
        res.sort(reverse=True)
        print(f"L{l}H{j}: same {same:.2f} | best induction-like:",[(n,round(float(v),2)) for v,n in res[:3]],"| worst:",[(n,round(float(v),2)) for v,n in res[-1:]])
# random baseline
Wq,Wk,Wv,Wo=head_mats(3,3); M=Wq.T@Wk
Q,_=np.linalg.qr(rng.normal(size=(384,R)))
print("random-subspace baseline same-token for L3H3:",nt(Q.T@M@Q))
```