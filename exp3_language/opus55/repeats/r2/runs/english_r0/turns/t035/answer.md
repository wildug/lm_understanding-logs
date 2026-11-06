```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
U,s,Vt = np.linalg.svd(W['W_proj.3'], full_matrices=False)
for k in [23,28,30]:
    Pk = U[:,:k]
    for nm in ['W_o.3','W_o.2','W_proj.2']:
        X = W[nm]
        print(k, nm, 'energy frac in top-%d of W_proj.3: %.3f (random %.3f)'%(k, np.linalg.norm(Pk.T@X)**2/np.linalg.norm(X)**2, k/384))
# per head of layer 3: OV output in top-28
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s_ = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s_]*w[None,:], W[f'W_k.{l}'][s_]*w[None,:], W[f'W_v.{l}'][s_]*w[None,:], W[f'W_o.{l}'][:, s_]
P28 = U[:,:28]
for j in range(6):
    q,k,v,o = head_mats(3,j); OV=o@v
    Uo,so,_=np.linalg.svd(OV)
    print(f'L3H{j} OV frac in top28 %.3f; top-5 output dirs frac:'%(np.linalg.norm(P28.T@OV)**2/np.linalg.norm(OV)**2), [round(float(np.linalg.norm(P28.T@Uo[:,i])**2),2) for i in range(5)])
# lnf not available; check W_fc.3 reading of top28 (should be low?)
print('W_fc.3 read frac of top28: %.3f'%(np.linalg.norm(W['W_fc.3']@P28)**2/np.linalg.norm(W['W_fc.3'])**2))
```