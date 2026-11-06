```python
import numpy as np
from sklearn.decomposition import FastICA
from scipy.stats import skew
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
cols=[]
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    u,s,_=np.linalg.svd(OV); cols.append(u[:,s>0.2])
C=np.linalg.qr(np.hstack(cols))[0]
T=np.linalg.svd(Fc-Fc@C@C.T,full_matrices=False)[2][:25].T
OV3=W['W_o.0'][:,192:256]@(W['W_v.0'][192:256]*w0)
A=Fc@T; Bp=Fc@OV3@T
best=None
for seed in range(3):
    ica=FastICA(n_components=25,random_state=seed,max_iter=3000,whiten='unit-variance')
    S=ica.fit_transform(A)
    U=ica.components_   # 25x25, S=(A-mean)@U.T
    print(seed, 'kurt sum', round(float(((S-S.mean(0))**4).mean(0).sum()/((S.std(0)**4).mean())),1))
    if seed==0: best=(S,U)
S,U=best
sg=np.sign(skew(S,axis=0)); U=U*sg[:,None]; S=S*sg
Rc=(A)@U.T; Rp=Bp@U.T
Rc=(Rc-Rc.mean(0))/Rc.std(0); Rp=(Rp-Rp.mean(0))/Rp.std(0)
np.save('/tmp/U.npy',U)
# token embedding directions u_k: check pairwise cosines
Un=U/np.linalg.norm(U,axis=1,keepdims=True)
print('max |cos| between token dirs', np.round(np.abs(Un@Un.T-np.eye(25)).max(),2))
for k in range(25):
    det=np.where(Rc[:,k]>4)[0]
    prof=Rp[det].mean(0) if len(det)>0 else np.zeros(25)
    print(k,'ndet',len(det),' skew %.1f'%skew(S[:,k]),' prev-profile top:', ' '.join(f'{j}:{prof[j]:+.1f}' for j in np.argsort(-prof)[:5]),' bottom:', ' '.join(f'{j}:{prof[j]:+.1f}' for j in np.argsort(prof)[:3]))
```