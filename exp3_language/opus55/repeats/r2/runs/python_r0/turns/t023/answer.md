```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
A=np.concatenate([W['W_v.0'][S(1)],W['W_v.0'][S(5)]],0)
U,s,Vt=np.linalg.svd(A)
rng=np.random.default_rng(0)
Rd=np.linalg.qr(rng.standard_normal((384,200)))[0]
def energy(M,vecs): return np.array([np.linalg.norm(M@v)**2 for v in vecs.T])
mats={'QK5':np.concatenate([W['W_q.0'][S(5)],W['W_k.0'][S(5)]],0),
      'QK1':np.concatenate([W['W_q.0'][S(1)],W['W_k.0'][S(1)]],0),
      'OV4':W['W_v.0'][S(4)], 'OV0':W['W_v.0'][S(0)],
      'QK2':np.concatenate([W['W_q.0'][S(2)],W['W_k.0'][S(2)]],0),
      'QK3':np.concatenate([W['W_q.0'][S(3)],W['W_k.0'][S(3)]],0),
      'FC0':W['W_fc.0']}
print('sv', s[:36].round(2))
for nm,M in mats.items():
    e=energy(M,Vt[:36].T); base=energy(M,Rd).mean()
    print(f'{nm:5s}', (e/base).round(1))
```