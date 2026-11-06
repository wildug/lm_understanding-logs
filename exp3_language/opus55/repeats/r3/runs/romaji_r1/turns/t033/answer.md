```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
for name,sl in [('H3',slice(192,256)),('H0',slice(0,64))]:
    V=W['W_v.0'][sl]*w0
    sv=np.linalg.svd(V,compute_uv=False)
    for k in [30,40,50]:
        R=np.linalg.svd(V)[2][:k].T
        s=np.linalg.svd(Fc@R,compute_uv=False)
        r=s[:-1]/s[1:]
        print(name,k, np.round(s[:34],1), ' max gap after', 15+np.argmax(r[15:33])+1)
# also: MLP0 projected onto union of all L0 V/Q/K row spaces
A=np.vstack([W[f'W_{m}.0']*w0 for m in 'qkv'])
for k in [60,100,150]:
    R=np.linalg.svd(A)[2][:k].T
    s=np.linalg.svd(Fc@R,compute_uv=False); r=s[:-1]/s[1:]
    print('L0QKV',k,np.round(s[18:34],1),' max gap after', 15+np.argmax(r[15:33])+1)
```