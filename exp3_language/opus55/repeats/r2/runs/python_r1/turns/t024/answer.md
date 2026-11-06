```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4)]),20)
T=insp(np.vstack([rd('W_v',0,j) for j in [1,2,3,5]]),27)
T=np.linalg.qr(T-P@(P.T@T))[0]
A=rd('W_q',0,0).T@rd('W_k',0,0)
u,s,vt=np.linalg.svd(A@T,full_matrices=False); X=vt[0]   # key-token pref in T coords
print('L0H0 keypref sv',np.round(s[:4],2))
def topdirs(M,k=4):
    u,s,vt=np.linalg.svd(M@T,full_matrices=False); return s[:k],vt[:k]
for nm,M in [('fc0',W['W_fc.0']*W['ln2_w.0']),('V1',rd('W_v',0,1)),('V5',rd('W_v',0,5)),('V2',rd('W_v',0,2)),('V3',rd('W_v',0,3)),('Q1',rd('W_q',0,1)),('K3',rd('W_k',0,3)),('Q3',rd('W_q',0,3))]:
    s_,v_=topdirs(M)
    # also energy fraction of X in M
    fr=np.linalg.norm(M@(T@X))**2/np.linalg.norm(M@T)**2
    print(nm,'sv',' '.join(f'{x:.2f}' for x in s_),'|cos X with top dirs',' '.join(f'{abs(v@X):.2f}' for v in v_),f'| X energy frac {fr:.3f} (uniform {1/27:.3f})')
```