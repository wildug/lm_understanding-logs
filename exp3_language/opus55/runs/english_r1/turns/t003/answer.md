```python
import numpy as np
H=6; hd=64
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]; V=W[f'W_v.{l}']*lw[None,:]
    O=W[f'W_o.{l}']
    return [(Q[64*j:64*j+64],K[64*j:64*j+64],V[64*j:64*j+64],O[:,64*j:64*j+64]) for j in range(H)]
HS=[heads(l) for l in range(4)]
C=np.eye(384)-np.ones((384,384))/384
def comp(R,Wo):
    # ratio of ||R Wo||^2 to expectation for random rotation
    num=np.linalg.norm(R@C@Wo)**2
    den=np.linalg.norm(R@C)**2*np.linalg.norm(C@Wo)**2/384
    return num/den
for l1 in range(3):
    for l2 in range(l1+1,4):
        print(f'--- writer L{l1} -> reader L{l2}')
        for name,idx in [('Q',0),('K',1),('V',2)]:
            M=np.array([[comp(HS[l2][h2][idx],HS[l1][h1][3]) for h2 in range(6)] for h1 in range(6)])
            print(name,'(rows writer head, cols reader head)'); print(np.round(M,2))
```