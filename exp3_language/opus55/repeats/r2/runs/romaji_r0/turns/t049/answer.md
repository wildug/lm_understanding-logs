```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
score=np.zeros(384)
for l in range(1,4): score+=np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
S=np.argsort(-score)[:10]
P=np.eye(384); P[S,S]=0
def outsp(M,k):
    U,_,_=np.linalg.svd(M,full_matrices=False); return U[:,:k]
spaces={'L0H3out':outsp(hp(0,3)[3]@hp(0,3)[2],20),'MLP0out':outsp(W['W_proj.0'],40),'L0read(tok+pos)':np.linalg.svd(np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']]))[2][:40].T}
kbs={}
for l in [1,2]:
    lb=W[f'ln1_b.{l}']
    for j in range(H):
        Wq,Wk,_,_=hp(l,j); sq=slice(j*hd,(j+1)*hd)
        qc=W[f'W_q.{l}'][sq]@lb
        kb=P@((qc@Wk)/8); kbs[(l,j)]=kb
        print(f'L{l}H{j} nonmassive keybias norm {np.linalg.norm(kb):.2f}', ' '.join(f'{n}:{np.linalg.norm(Sx.T@kb)**2/np.linalg.norm(kb)**2:.2f}' for n,Sx in spaces.items()))
K=np.array([v/np.linalg.norm(v) for v in kbs.values()])
print('cosine between keybias dirs:\n',(K@K.T).round(2))
```