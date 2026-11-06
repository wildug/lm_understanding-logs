```python
import numpy as np
w0=W['ln1_w.0']; b0=W['ln1_b.0']
heads0={}
for h in range(6):
    s=slice(64*h,64*h+64)
    Q=W['W_q.0'][s]*w0; K=W['W_k.0'][s]*w0; V=W['W_v.0'][s]*w0; O=W['W_o.0'][:,s]
    heads0[h]=(Q,K,V,O)
# OV input plane of H5 (reference) 
OV5=heads0[5][3]@heads0[5][2]
_,_,vt5=np.linalg.svd(OV5); P=vt5[:2]   # 2 x 384 in h-space
for h in range(6):
    Q,K,V,O=heads0[h]
    M=Q.T@K
    u,s,vt=np.linalg.svd(M)
    a=u[:,0]; bb=vt[0]
    print(h,'QK sv1 %.2f'%s[0],'a.b=%.2f'%(a@bb), ' |P a|=%.2f |P b|=%.2f'%(np.linalg.norm(P@a),np.linalg.norm(P@bb)),
          ' qbias.a=%.2f'%(a@(W['W_q.0'][64*h:64*h+64]@b0 @ (W['W_q.0'][64*h:64*h+64]*w0) )/1 if False else '')
    # fraction of K row space energy in P plane, vs random 2/384
    print('   energy of Q,K,V rows in plane P: %.3f %.3f %.3f (random %.3f)'%(np.linalg.norm(Q@P.T)**2/np.linalg.norm(Q)**2,np.linalg.norm(K@P.T)**2/np.linalg.norm(K)**2,np.linalg.norm(V@P.T)**2/np.linalg.norm(V)**2,2/384))
# plane P vs ln1_w scaling: which coordinates
print('top coords of P plane', [ (i, round(float(np.linalg.norm(P[:,i])),2), round(float(w0[i]),2)) for i in np.argsort(-np.linalg.norm(P,axis=0))[:12]])
```