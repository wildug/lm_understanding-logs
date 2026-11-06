```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
def outsp(M,k): return np.linalg.svd(M,full_matrices=False)[0][:,:k]
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4)]),20)
T=insp(np.vstack([rd('W_v',0,1),rd('W_v',0,5)]),27)
S={'T':T,'P':P,'avg':outsp(np.hstack([ov(0,4),ov(0,0)]),3),'o5':outsp(ov(0,5),20),'o1':outsp(ov(0,1),20),'o2':outsp(ov(0,2),12),'o3':outsp(ov(0,3),8),'M0':outsp(W['W_proj.0'],40)}
for j in range(6):
    A=rd('W_q',1,j).T@rd('W_k',1,j); n=np.linalg.norm(A)
    res=[]
    for a,X in S.items():
        for c,Y in S.items():
            v=np.linalg.norm(X.T@A@Y)/n
            res.append((v,f'{a}>{c}'))
    res.sort(reverse=True)
    print(f'L1H{j} '+' '.join(f'{nm}:{v:.2f}' for v,nm in res[:7]))
```