```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
d=384; H=6; hd=64
def heads(l):
    g=W[f'ln1_w.{l}']; out=[]
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]*g; Wk=W[f'W_k.{l}'][s]*g; Wv=W[f'W_v.{l}'][s]*g; Wo=W[f'W_o.{l}'][:,s]
        out.append(dict(QK=Wq.T@Wk/8.0, OV=Wo@Wv, Wq=Wq,Wk=Wk,Wv=Wv,Wo=Wo))
    return out
Hs=[heads(l) for l in range(4)]
def comp(A,B):
    return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
rng=np.random.default_rng(0)
for L in range(1,4):
    for E in range(L):
        print(f"--- later layer {L}, earlier layer {E}: rows = later head, cols = earlier head")
        for kind in ['K','Q','V']:
            M=np.zeros((6,6))
            for a in range(6):
                for b in range(6):
                    QK=Hs[L][a]['QK']; OVe=Hs[E][b]['OV']
                    if kind=='K': M[a,b]=comp(QK,OVe)
                    elif kind=='Q': M[a,b]=comp(QK.T,OVe)
                    else: M[a,b]=comp(Hs[L][a]['OV'],OVe)
            print(kind); print(M)
# baseline: random orthogonal
Q,_=np.linalg.qr(rng.normal(size=(384,384)))
print("baseline K L1H0 vs rotated L0H3:",comp(Hs[1][0]['QK'],Q@Hs[0][3]['OV']@Q.T), comp(Hs[1][0]['QK'],Q@Hs[0][5]['OV']@Q.T))
```