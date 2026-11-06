```python
import numpy as np, scipy.linalg as sl
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wq3,Wk3,Wv3,Wo3=hp(0,3); B3=Wq3.T@Wk3/8
_,S,Vt=np.linalg.svd(np.vstack([Wq3,Wk3])); Ps=Vt[:20].T
Bp=Ps.T@B3@Ps
T_,Z=sl.schur(Bp,output='real')
planes=[]; i=0; n=Bp.shape[0]
while i<n:
    if i+1<n and abs(T_[i+1,i])>1e-8:
        blk=T_[i:i+2,i:i+2]; Q=Ps@Z[:,i:i+2]
        planes.append(Q); i+=2
    else: i+=1
info=[]
for Q in planes:
    b=Q.T@B3@Q; a=(b[0,0]+b[1,1])/2; s=(b[1,0]-b[0,1])/2
    info.append((np.hypot(a,s),np.arctan2(abs(s),a),np.sign(s)))
print('L0H3 planes mag/angle(deg):',[(round(m,3),round(np.degrees(t))) for m,t,_ in info])
def profile(B,maxd=12):
    prof=np.zeros(maxd+1)
    for Q,(m3,w,sg) in zip(planes,info):
        b=Q.T@B@Q; a=(b[0,0]+b[1,1])/2; s=sg*(b[1,0]-b[0,1])/2
        for d in range(maxd+1): prof[d]+=a*np.cos(w*d)+s*np.sin(w*d)
    return prof
for l in range(4):
    for j in range(H):
        Wq,Wk,Wv,Wo=hp(l,j); B=Wq.T@Wk/8
        p=profile(B); 
        print(f'L{l}H{j} offset0..12:', (p*100).round(1), ' argmax', int(np.argmax(p)))
```