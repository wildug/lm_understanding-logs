```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
uq,sq,vk=np.linalg.svd(QKl(0,3)); print('L0H3 QK sv',sq[:40])
Q3=uq[:,:20]; K3=vk[:20].T
_,s3,v3=np.linalg.svd(OVl(0,3)); print('L0H3 OV sv',s3[:40]); V3=v3[:28].T
for j in [0,1,2,4,5]:
    u,s,vt=np.linalg.svd(QKl(0,j))
    q=u[:,0]; k=vt[0]
    _,so,vo=np.linalg.svd(OVl(0,j))
    print(f'L0H{j}: q: Q3 {np.linalg.norm(Q3.T@q)**2:.2f} K3 {np.linalg.norm(K3.T@q)**2:.2f} V3 {np.linalg.norm(V3.T@q)**2:.2f} | k: Q3 {np.linalg.norm(Q3.T@k)**2:.2f} K3 {np.linalg.norm(K3.T@k)**2:.2f} V3 {np.linalg.norm(V3.T@k)**2:.2f} | v1: Q3 {np.linalg.norm(Q3.T@vo[0])**2:.2f} V3 {np.linalg.norm(V3.T@vo[0])**2:.2f} v2: Q3 {np.linalg.norm(Q3.T@vo[1])**2:.2f} V3 {np.linalg.norm(V3.T@vo[1])**2:.2f}')
print('baseline 20/384=%.3f 28/384=%.3f'%(20/384,28/384))
# L0H0 detail
u,s,vt=np.linalg.svd(QKl(0,0)); _,so,vo=np.linalg.svd(OVl(0,0))
print('L0H0 QK top5 dirs in Q3,K3,V3:',[ (round(np.linalg.norm(Q3.T@u[:,i])**2,2), round(np.linalg.norm(K3.T@vt[i])**2,2), round(np.linalg.norm(V3.T@u[:,i])**2,2), round(np.linalg.norm(V3.T@vt[i])**2,2)) for i in range(5)])
print('L0H0 OV in V3:', [round(np.linalg.norm(V3.T@vo[i])**2,2) for i in range(8)], ' in Q3:',[round(np.linalg.norm(Q3.T@vo[i])**2,2) for i in range(8)])
```