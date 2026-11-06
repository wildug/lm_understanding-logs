```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    Wq=W[f'W_q.{l}'][s]*g; Wk=W[f'W_k.{l}'][s]*g; Wv=W[f'W_v.{l}'][s]*g; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
Wq3,Wk3,Wv3,Wo3=head(0,3); Wq0,Wk0,Wv0,Wo0=head(0,0)
S={}
S['T']=rowsp(Wv3,20)
S['P']=rowsp(np.vstack([Wq3,Wk3]),16)
S['O3']=colsp(Wo3@Wv3,20)
S['O0']=colsp(Wo0@Wv0,12)
Fm=np.hstack([colsp(head(0,j)[3]@head(0,j)[2],2) for j in [1,2,4,5]])
S['F']=colsp(Fm,4)
S['M0']=colsp(W['W_proj.0'],30)
for k,v in S.items(): print(k, v.shape)
# check mutual overlaps
names=list(S)
for a in names:
    print(a, [round(float(np.linalg.norm(S[a].T@S[b])**2/min(S[a].shape[1],S[b].shape[1])),2) for b in names])
for L in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=head(L,j); QK=Wq.T@Wk; tot=np.linalg.norm(QK)**2
        out=[]
        for a in ['T','P','O3','O0','F','M0']:
            row=[]
            for b in ['T','P','O3','O0','F','M0']:
                A=S[a];B=S[b]
                e=np.linalg.norm(A.T@QK@B)**2/tot
                row.append(e/(A.shape[1]*B.shape[1]/384**2))
            out.append(row)
        print(f"L{L}H{j} rows=query sub [T,P,O3,O0,F,M0], cols=key sub; enrichment over random")
        print(np.array(out))
```