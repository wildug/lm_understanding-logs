```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
Wq3,Wk3,Wv3,Wo3=head(0,3); Wq0,Wk0,Wv0,Wo0=head(0,0)
S={}
S['T']=rowsp(Wv3,20); S['P']=rowsp(np.vstack([Wq3,Wk3]),16); S['O3']=colsp(Wo3@Wv3,20); S['O0']=colsp(Wo0@Wv0,12)
S['F']=colsp(np.hstack([colsp(head(0,j)[3]@head(0,j)[2],2) for j in [1,2,4,5]]),2)
S['M0']=colsp(W['W_proj.0'],30)
for l in [1,2]:
    S[f'O{l}']=colsp(np.hstack([head(l,j)[3]@head(l,j)[2] for j in range(6)]),40)
    S[f'M{l}']=colsp(W[f'W_proj.{l}'],30)
names=list(S)
print("V-side energy enrichment (fraction of ||Wv||^2 in subspace / (dim/384)); also Q and K side")
for L in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=head(L,j)
        def en(M): return " ".join(f"{n}:{(np.linalg.norm(M@S[n])**2/np.linalg.norm(M)**2)/(S[n].shape[1]/384):5.1f}" for n in names if not (n[0] in 'OM' and n[1:].isdigit() and int(n[1:])>=L and n not in ['O3','O0']))
        print(f"L{L}H{j} V: {en(Wv)}")
# MLP inputs
for L in range(4):
    Fc=W[f'W_fc.{L}']*W[f'ln2_w.{L}']
    print(f"MLP{L} in:", " ".join(f"{n}:{(np.linalg.norm(Fc@S[n])**2/np.linalg.norm(Fc)**2)/(S[n].shape[1]/384):5.1f}" for n in names))
```