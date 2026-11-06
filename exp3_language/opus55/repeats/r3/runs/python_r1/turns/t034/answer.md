```python
import numpy as np
hd=64
fc=W['W_fc.0']*W['ln2_w.0']
group=[1228,1501,355,706]
f=fc[group].mean(0); f=f/np.linalg.norm(f)
idx=np.argsort(-np.abs(f))[:10]; print('group dir top dims', idx.tolist(), f[idx].round(2).tolist(), 'kurt', round(float((f**4).sum()*384),1))
# Since ln2_w scaling: direction in xhat space. Check reading by layer-0 attention matrices (with ln1_w.0 scaling)
w0=W['ln1_w.0']
for nm in ['W_q.0','W_k.0','W_v.0']:
    M=W[nm]*w0
    r=[float(np.linalg.norm(M[j*64:(j+1)*64]@f)/ (np.linalg.norm(M[j*64:(j+1)*64])/np.sqrt(384))) for j in range(6)]
    print(nm,'reading of group dir relative to random dir:', np.round(r,2).tolist())
# fraction of residual written by attn0 heads into f
for j in range(6):
    o=W['W_o.0'][:,j*64:(j+1)*64]; print('W_o.0 head',j,'write to f rel random', round(float(np.linalg.norm(f@o)/(np.linalg.norm(o)/np.sqrt(384))),2))
print('ln1_w.0 at top dims', w0[idx].round(2).tolist(), ' ln2_w.0', W['ln2_w.0'][idx].round(2).tolist())
for l in range(1,4):
    for nm in ['W_q','W_k','W_v']:
        M=W[f'{nm}.{l}']*W[f'ln1_w.{l}']
        r=[float(np.linalg.norm(M[j*64:(j+1)*64]@f)/(np.linalg.norm(M[j*64:(j+1)*64])/np.sqrt(384))) for j in range(6)]
        print(l,nm,np.round(r,1).tolist())
```