```python
import numpy as np
C=np.eye(384)-np.ones((384,384))/384
U,S,Vt=np.linalg.svd(C@W['W_o.0'])
print('W_o.0 sv',np.round(S[:10],2))
for j in range(6):
    blk=W['W_o.0'][:,64*j:64*j+64]
    print('head',j,'norm',round(float(np.linalg.norm(blk)),2),'sv',np.round(np.linalg.svd(C@blk,compute_uv=False)[:5],2),
          'proj on top2 dirs',np.round(np.linalg.norm(U[:,:2].T@C@blk,axis=1),2))
K1=W['W_k.1']*W['ln1_w.1'][None,:]
for d in range(4):
    u=U[:,d]
    print('dir',d,'K1 read per head',[round(float(np.linalg.norm(K1[64*j:64*j+64]@u)),2) for j in range(6)],
          'Q1',[round(float(np.linalg.norm((W['W_q.1']*W['ln1_w.1'][None,:])[64*j:64*j+64]@u)),2) for j in range(6)])
# typical column norms of K1
print('K1 typical read of random unit dir', np.mean([np.linalg.norm(K1[0:64]@ (lambda v:v/np.linalg.norm(v))(np.random.randn(384))) for _ in range(50)]))
# concentration of top dirs in residual coords
for d in range(2):
    u=U[:,d]; idx=np.argsort(-np.abs(u))[:10]; print('dir',d,'top coords',idx, np.round(u[idx],2))
print('ln1_w.1 at those', np.round(W['ln1_w.1'][np.argsort(-np.abs(U[:,0]))[:10]],2))
```