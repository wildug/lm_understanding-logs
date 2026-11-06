```python
import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
HEADS=6; hd=64
def head(l,j):
    s=slice(j*hd,(j+1)*hd); D1=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*D1, W[f'W_k.{l}'][s]*D1, W[f'W_v.{l}'][s]*D1, W[f'W_o.{l}'][:,s]
Wq3,Wk3,Wv3,Wo3=head(0,3)
QK3=Wq3.T@Wk3
Ul,Sl,Vl=np.linalg.svd(QK3)
# position-ish subspace P: top-30 left & right singular vectors of L0H3 QK
B=np.hstack([Ul[:,:30],Vl[:30].T])
Qb,_=np.linalg.qr(B)
sv=np.linalg.svd(B,compute_uv=False)
Pb=Qb[:,:int((sv>0.3*sv[0]).sum())]
print("P dim",Pb.shape[1])
PP=Pb@Pb.T
# token-ish subspace T: top-24 right singular vecs of OV of L0H3
_,S3,Vt3=np.linalg.svd(Wo3@Wv3)
T=Vt3[:24].T; PT=T@T.T
od=[21,39,58,99,184]
mask=np.zeros(384,bool); mask[[21,39,58,99]]=True
print("head: QK frac PP | TT | outlier-key-energy frac | outlier-query frac | V-read in P | V-read in T | OVout in P | OVout in T")
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=head(l,j)
        QK=Wq.T@Wk; tot=np.linalg.norm(QK)**2
        pp=np.linalg.norm(PP@QK@PP)**2/tot; tt=np.linalg.norm(PT@QK@PT)**2/tot
        ok=np.linalg.norm(Wk[:,mask])**2/np.linalg.norm(Wk)**2
        oq=np.linalg.norm(Wq[:,mask])**2/np.linalg.norm(Wq)**2
        vp=np.linalg.norm(Wv@Pb)**2/np.linalg.norm(Wv)**2; vt=np.linalg.norm(Wv@T)**2/np.linalg.norm(Wv)**2
        op=np.linalg.norm(PP@Wo)**2/np.linalg.norm(Wo)**2; ot=np.linalg.norm(PT@Wo)**2/np.linalg.norm(Wo)**2
        print("L%dH%d  PP %.3f TT %.3f | key-outl %.3f q-outl %.3f | Vread P %.3f T %.3f | Wo-out P %.3f T %.3f"%(l,j,pp,tt,ok,oq,vp,vt,op,ot))
print("baselines: P frac %.3f T frac %.3f"%(Pb.shape[1]/384,24/384))
# QK energy excluding the outlier key dims: spectrum of top 6 sv for L1..L3
print()
print("QK top sv after removing outlier dims 21,39,58,99 from the key side")
for l in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=head(l,j)
        Wk2=Wk.copy(); Wk2[:,[21,39,58,99]]=0
        a=np.linalg.svd(Wq.T@Wk,compute_uv=False)[:4]; b=np.linalg.svd(Wq.T@Wk2,compute_uv=False)[:4]
        print("L%dH%d full"%(l,j),a,"no-outl",b)
```