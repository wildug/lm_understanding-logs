```python
import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
HEADS=6; hd=64
def head(l,j):
    s=slice(j*hd,(j+1)*hd); D1=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*D1, W[f'W_k.{l}'][s]*D1, W[f'W_v.{l}'][s]*D1, W[f'W_o.{l}'][:,s]
Wq3,Wk3,Wv3,Wo3=head(0,3)
_,S3,Vt3=np.linalg.svd(Wo3@Wv3)
for kT in (20,26):
    T=Vt3[:kT].T
    print("=== induction-style token-matching test in T (dim %d): trace(T^T N T)/nuclear, N = QK_target @ OV_source"%kT)
    res=[]
    for l2 in range(0,4):
        for h2 in range(6):
            Wq2,Wk2,_,_=head(l2,h2)
            QK=Wq2.T@Wk2
            # direct
            Nd=T.T@QK@T
            res.append((np.trace(Nd)/np.linalg.svd(Nd,compute_uv=False).sum(),l2,h2,-1,-1,np.linalg.norm(Nd)))
            for l1 in range(l2):
                for h1 in range(6):
                    _,_,Wv1,Wo1=head(l1,h1)
                    N=T.T@(QK@(Wo1@Wv1))@T
                    res.append((np.trace(N)/np.linalg.svd(N,compute_uv=False).sum(),l2,h2,l1,h1,np.linalg.norm(N)))
    res.sort(key=lambda r:-r[0])
    for r in res[:14]:
        print("target L%dH%d key-source %s ratio %.3f  |N_T|=%.3f"%(r[1],r[2],"direct" if r[3]<0 else "L%dH%d"%(r[3],r[4]),r[0],r[5]))
    # for each target head the best source
print()
print("== cos between L0 rank-1 q-vecs and k-vecs")
qs={};ks={}
for j in (0,1,2,4):
    Wq,Wk,_,_=head(0,j)
    Ul,Sl,Vl=np.linalg.svd(Wq.T@Wk)
    qs[j]=Ul[:,0]; ks[j]=Vl[0]
for a in (0,1,2,4):
    print("q",a,[round(abs(float(qs[a]@qs[b])),2) for b in (0,1,2,4)],"  k",a,[round(abs(float(ks[a]@ks[b])),2) for b in (0,1,2,4)])
# energy of vectors in P, T
Ul,Sl,Vl=np.linalg.svd(Wq3.T@Wk3)
B=np.hstack([Ul[:,:30],Vl[:30].T]); Qb,_=np.linalg.qr(B); sv=np.linalg.svd(B,compute_uv=False); Pb=Qb[:,:int((sv>0.3*sv[0]).sum())]
T=Vt3[:24].T
for j in (0,1,2,4):
    for nm,v in (("q",qs[j]),("k",ks[j])):
        print("L0H%d %s-vec energy in P %.2f in T %.2f"%(j,nm,np.linalg.norm(Pb.T@v)**2,np.linalg.norm(T.T@v)**2))
# loading of k-vecs on T singular directions
for j in (0,1,2,4):
    c=Vt3[:12]@ks[j]; print("k-vec L0H%d coef on OV3 right sv 1..12"%j,c)
```