```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
score=np.zeros(384)
for l in range(1,4): score+=np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
sp10=np.argsort(-score)[:10]
def outsp(M,k):
    U,S,_=np.linalg.svd(M,full_matrices=False); return U[:,:k]
spaces={'L0H3out':outsp(hp(0,3)[3]@hp(0,3)[2],20),'MLP0out':outsp(W['W_proj.0'],40),'MLP1out':outsp(W['W_proj.1'],40),'MLP2out':outsp(W['W_proj.2'],40),
        'L1out':outsp(W['W_o.1'],40),'L2out':outsp(W['W_o.2'],40)}
M10=np.zeros((384,10)); 
for i,d in enumerate(sp10): M10[d,i]=1
spaces['massive10']=M10
for j in range(6):
    Wq,Wk,Wv,Wo=hp(3,j); OV=Wo@Wv; tot=np.linalg.norm(OV)**2
    print(f'L3H{j} V-in energy:', ' '.join(f'{n}:{np.linalg.norm(OV@S)**2/tot:.2f}' for n,S in spaces.items()), '| out massive10 %.2f'%(np.linalg.norm(M10.T@OV)**2/tot))
print('random expectation for 40-dim:',40/384, '10-dim', 10/384)
```