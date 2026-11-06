```python
import numpy as np
hd=64
for l in range(4):
    w1=W[f'ln1_w.{l}']; b1=W[f'ln1_b.{l}']
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]; Wk=W[f'W_k.{l}'][s]
        qb=Wq@b1; kb=Wk@b1
        # key-direction from query bias: logit term qb . Wk (w*z)
        vk=(Wk*w1[None,:]).T@qb/8
        vq=(Wq*w1[None,:]).T@kb/8
        print(f'L{l}H{j} |Wq|={np.linalg.norm(Wq*w1):.2f} |Wk|={np.linalg.norm(Wk*w1):.2f} |Wv|={np.linalg.norm(W[f"W_v.{l}"][s]*w1):.2f} |Wo|={np.linalg.norm(W[f"W_o.{l}"][:,s]):.2f} |qb|={np.linalg.norm(qb):.2f} |kb|={np.linalg.norm(kb):.2f} |qbias->key dir|={np.linalg.norm(vk):.3f} (x sqrt384={np.linalg.norm(vk)*19.6:.2f}) qb.kb/8={qb@kb/8:.2f}')
```