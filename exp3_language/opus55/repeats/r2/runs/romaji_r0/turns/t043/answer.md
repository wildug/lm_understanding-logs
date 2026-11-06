```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
score=np.zeros(384)
for l in range(1,4): score+=np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
S=np.argsort(-score)[:40]
A=W['W_proj.3'].copy(); A[S]=0
Ua,Sa,_=np.linalg.svd(A,full_matrices=False)
coef=Ua[:,:30].T@A   # 30 x 1536
fc=W['W_fc.3']*W['ln2_w.3']   # 1536 x 384
mass=np.argsort(-score)[:10]
fc_mass_frac=np.sum(fc[:,mass]**2,axis=1)/np.sum(fc**2,axis=1)
fc_norm=np.linalg.norm(fc,axis=1)
fcb=W['W_fc.3']@W['ln2_b.3']   # neuron bias from ln bias
print('overall neuron fc massive-frac median %.3f'%np.median(fc_mass_frac))
for i in list(range(0,24,3))+[20,21,22,23,24,25,26,27]:
    c=coef[i]; idx=np.argsort(-np.abs(c))[:30]
    print(f'dir {i} sv {Sa[i]:.1f}: top30 neurons share of |coef|^2 {np.sum(c[idx]**2)/np.sum(c**2):.2f}; their fc massive-frac median {np.median(fc_mass_frac[idx]):.3f}; fc-bias mean {np.mean(fcb[idx]):.2f} (all {np.mean(fcb):.2f}); fc norm med {np.median(fc_norm[idx]):.2f} (all {np.median(fc_norm):.2f})')
```