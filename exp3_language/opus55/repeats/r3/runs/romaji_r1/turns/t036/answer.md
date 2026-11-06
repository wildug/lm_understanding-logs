```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
H3V=W['W_v.0'][192:256]*w0; H0V=W['W_v.0'][0:64]*w0
Fc=W['W_fc.0']*w2
QK3=np.vstack([W['W_q.0'][192:256]*w0,W['W_k.0'][192:256]*w0])
def rd(M,v): return np.linalg.norm(M@v)/np.linalg.norm(M)*np.sqrt(384)
# combined token reader: H3V and H0V normalized, find directions read strongly by both: use product of projectors
def topspace(M,k): return np.linalg.svd(M)[2][:k].T
for k in [30,35,40]:
    A=topspace(H3V,k); B=topspace(H0V,k)
    c=np.linalg.svd(A.T@B,compute_uv=False)
    print(k,'H3V vs H0V cos', np.round(c[:32],2))
# Weighted stack and check H3QK reading of resulting directions
Mst=np.vstack([H3V/np.linalg.norm(H3V),H0V/np.linalg.norm(H0V)])
u,s,vt=np.linalg.svd(Mst)
print('stack sv', np.round(s[:40]*10,2))
print('QK3 read', np.round([rd(QK3,vt[i]) for i in range(40)],1))
print('Fc read', np.round([rd(Fc,vt[i]) for i in range(40)],1))
```