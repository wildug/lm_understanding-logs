```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
from scipy.stats import kurtosis
score=np.zeros(384)
for l in range(1,4): score+=np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
for ns in [0,10,40]:
    S=np.argsort(-score)[:ns]
    A=W['W_proj.3'].copy(); A[S]=0
    keep=np.setdiff1d(np.arange(384),S)
    Ua,Sa,_=np.linalg.svd(A,full_matrices=False)
    pr=[1/np.sum(Ua[keep,i]**4) for i in range(34)]   # participation ratio (max = len(keep))
    ku=[kurtosis(Ua[keep,i]) for i in range(34)]
    print(ns,'sv',Sa[:34].round(1))
    print('   PR',np.round(pr).astype(int))
    print('   kurt',np.round(ku,1))
# compare with neuron-level: W_proj.3 columns' projection onto weak dims - are there neurons dedicated to them (sparse)?
```