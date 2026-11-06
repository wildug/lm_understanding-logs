```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
V4=insp(rd('W_v',0,4),3); V0=insp(rd('W_v',0,0),2)
T=insp(np.vstack([rd('W_v',0,1),rd('W_v',0,5)]),28)
K1=insp(rd('W_k',0,1),10); K5=insp(rd('W_k',0,5),10); Q1=insp(rd('W_q',0,1),10); Q5=insp(rd('W_q',0,5),10)
for nm,B in [('T',T),('K1',K1),('K5',K5),('Q1',Q1),('Q5',Q5)]:
    print(nm,'V4 dirs',' '.join(f'{np.linalg.norm(B.T@V4[:,i])**2:.2f}' for i in range(3)),'V0 dirs',' '.join(f'{np.linalg.norm(B.T@V0[:,i])**2:.2f}' for i in range(2)))
print('K1 vs T',np.round(np.linalg.svd(K1.T@T,compute_uv=False)[:5],2),' Q1 vs T',np.round(np.linalg.svd(Q1.T@T,compute_uv=False)[:5],2))
print('K1 vs K5',np.round(np.linalg.svd(K1.T@K5,compute_uv=False),2))
print('Q1 vs Q5',np.round(np.linalg.svd(Q1.T@Q5,compute_uv=False),2))
g=W['ln1_w.0']; b=W['ln1_b.0']
print('V4 dir . b(normalized)',' '.join(f'{V4[:,i]@b/np.linalg.norm(b):+.2f}' for i in range(3)))
```