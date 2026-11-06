```python
import numpy as np
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False)
for k in [23,25,27,29,31]:
    P=U[:,:k]
    out=[]
    for j in range(6):
        s=slice(64*j,64*j+64); d=W['ln1_w.3']
        OV=W['W_o.3'][:,s]@(W['W_v.3'][s]*d)
        out.append(np.linalg.norm(P.T@OV)**2/np.linalg.norm(OV)**2)
    print('k',k,'baseline',round(k/384,3),'L3 head OV energy in proj3 top-k:',np.round(out,3))
# also how much of W_proj.2, W_o.2 outputs lie there
P=U[:,:29]
for nm in ['W_proj.2','W_proj.1','W_proj.0','W_o.2','W_o.1','W_o.0']:
    print(nm, round(float(np.linalg.norm(P.T@W[nm])**2/np.linalg.norm(W[nm])**2),3))
# what reads the proj3 top subspace: ln1 of layer3 reading
for nm in ['W_q.3','W_k.3','W_v.3','W_fc.3','W_fc.2']:
    l=nm[-1]; d=W[('ln1_w.' if 'fc' not in nm else 'ln2_w.')+l]
    M=W[nm]*d
    print('read',nm, round(float(np.linalg.norm(M@P)**2/np.linalg.norm(M)**2),3))
print('ln weight inside P vs outside: lnf unknown; ln2_w.3 mean diag in P', float(np.sum((P**2)*W['ln2_w.3'][:,None])/29), float(W['ln2_w.3'].mean()))
```