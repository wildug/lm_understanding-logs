```python
import numpy as np
np.set_printoptions(linewidth=200)
hs=lambda j: slice(64*j,64*j+64)
def QK(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*d).T@(W[f'W_k.{l}'][s]*d)
def OV(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*d)
O=np.linalg.svd(np.hstack([np.linalg.svd(OV(0,j))[0][:,:3] for j in [0,1,4,5]]))[0][:,:3]
O2=np.linalg.svd(OV(0,2))[0][:,:20]   # prev-token output subspace
for l in [1,2,3]:
    for j in range(6):
        A=QK(l,j); n=np.linalg.norm(A)
        blk=O.T@A@O; ev=np.linalg.eigvals(blk)
        kO=np.linalg.norm(A@O)/n            # key side in O
        qO=np.linalg.norm(O.T@A)/n          # query side in O
        kP=np.linalg.norm(A@O2)/n
        # query-side directions that talk to key-O
        qv=np.linalg.svd(A@O,compute_uv=False)
        print(f'L{l}H{j}: |k in O| {kO:.2f} |q in O| {qO:.2f} |k in prevtok-out| {kP:.2f} | O-block eig',np.round(ev,2),'| A@O sv',np.round(qv,2))
```