```python
import numpy as np, itertools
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
A=Fc@T
OV3=W['W_o.0'][:,192:256]@(W['W_v.0'][192:256]*w0)
ica=FastICA(n_components=25,random_state=0,max_iter=3000,whiten='unit-variance')
S=ica.fit_transform(A); U=ica.components_
sg=np.sign(skew(S,axis=0)); U=U*sg[:,None]
Rc=A@U.T; Rp=(Fc@OV3@T)@U.T
Rcz=(Rc-Rc.mean(0))/Rc.std(0); Rpz=(Rp-Rp.mean(0))/Rp.std(0)
B=np.maximum(Rpz-1,0).T@np.maximum(Rcz-1,0)   # prev x cur co-detection
B=B/B.sum()
np.set_printoptions(linewidth=250,precision=0,suppress=True)
print(np.round(B*1000).astype(int))
# greedy search: partition into A (size m) and rest; minimize mass in (rest->rest) block normalized by block size
best={}
rng=np.random.default_rng(0)
for m in [4,5,6,7,8]:
    bestv=1e9;bestA=None
    for trial in range(300):
        Aset=set(rng.choice(25,m,replace=False))
        improved=True
        while improved:
            improved=False
            for i in list(Aset):
                for j in range(25):
                    if j in Aset: continue
                    newA=(Aset-{i})|{j}
                    Bm=[k for k in range(25) if k not in newA]
                    v=B[np.ix_(Bm,Bm)].sum()/(len(Bm)**2/625)
                    Bc=[k for k in range(25) if k not in Aset]
                    vc=B[np.ix_(Bc,Bc)].sum()/(len(Bc)**2/625)
                    if v<vc-1e-12:
                        Aset=newA; improved=True; break
                if improved: break
        Bc=[k for k in range(25) if k not in Aset]
        vc=B[np.ix_(Bc,Bc)].sum()/(len(Bc)**2/625)
        if vc<bestv: bestv=vc;bestA=sorted(Aset)
    # random baseline
    rv=[]
    for t in range(2000):
        Aset=rng.choice(25,m,replace=False); Bc=[k for k in range(25) if k not in Aset]
        rv.append(B[np.ix_(Bc,Bc)].sum()/(len(Bc)**2/625))
    print(m, 'best ratio %.2f'%bestv, bestA, ' random mean %.2f min %.2f'%(np.mean(rv),np.min(rv)))
```