```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]
    return [(Q[64*j:64*j+64],K[64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
lw0=W['ln1_w.0']
Q2,K2=HS[0][2]
u,s,vt=np.linalg.svd(np.concatenate([Q2,K2])); P=vt[:24].T
FC=W['W_fc.0']*W['ln2_w.0']
fr=np.linalg.norm(FC@P,axis=1)**2/np.linalg.norm(FC,axis=1)**2
print('MLP0 neuron P-fraction percentiles',np.round(np.percentile(fr,[50,90,95,99,100]),3),' random exp',24/384)
pos_neurons=np.where(fr>0.3)[0]; print('n positional neurons',len(pos_neurons))
if len(pos_neurons)>0:
    Wp=W['W_proj.0'][:,pos_neurons]
    Uq,Sq,_=np.linalg.svd(Wp,full_matrices=False); k=min(20,len(pos_neurons)); Sp=Uq[:,:k]
    print('proj sv',np.round(Sq[:k],2))
    for l in [1,2,3]:
        for h in range(6):
            Q,K=HS[l][h]; M=Q.T@K
            m=Sp.T@M@Sp
            ev=np.linalg.eigvals(m); ev=ev[np.argsort(-np.abs(ev))]
            print(f'L{l}H{h} |SMS|={np.linalg.norm(m):.2f} frac={np.linalg.norm(m)/np.linalg.norm(M):.3f} (rand {k/384:.3f})',' '.join(f'{abs(x):.2f}@{np.degrees(np.angle(x)):.0f}' for x in ev[:6]))
```