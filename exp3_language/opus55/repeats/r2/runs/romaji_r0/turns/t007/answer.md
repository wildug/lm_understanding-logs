```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def subsp(A,k):  # top-k right singular vectors of A (rows space)
    U,S,Vt=np.linalg.svd(A,full_matrices=False); return Vt[:k].T, S
for j in [0,3,1,5]:
    Wq,Wk,Wv,Wo=hp(0,j)
    B=Wq.T@Wk/8
    ev=np.linalg.eigvals(B); ev=ev[np.argsort(-np.abs(ev))][:24]
    print(f'L0H{j} eig (abs, angle deg):', ' '.join(f'{abs(e):.3f}/{np.degrees(np.angle(e)):.0f}' for e in ev))
    Sq,sq=subsp(Wq,20); Sk,sk=subsp(Wk,20); Sv,sv=subsp(Wv,20)
    print('   sv q',sq[:20].round(2)); print('   sv k',sk[:20].round(2)); print('   sv v',sv[:20].round(2))
    for a,b,n in [(Sq,Sk,'q-k'),(Sq,Sv,'q-v'),(Sk,Sv,'k-v')]:
        c=np.linalg.svd(a.T@b,compute_uv=False); print('   overlap',n,c[:20].round(2))
```