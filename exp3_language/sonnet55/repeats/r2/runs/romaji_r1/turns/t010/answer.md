```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
HEADS=6; hd=64
def head(l,j):
    s=slice(j*hd,(j+1)*hd); D1=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*D1, W[f'W_k.{l}'][s]*D1, W[f'W_v.{l}'][s]*D1, W[f'W_o.{l}'][:,s]
Wq3,Wk3,Wv3,Wo3=head(0,3)
Wq,Wk,Wv,Wo=head(3,3)
N=Wq.T@Wk@Wo3@Wv3
w,V=np.linalg.eig(N)
order=np.argsort(-w.real)[:24]
Vt=V[:,order]; wt=w[order]
print("eigs:",np.round(wt.real,3))
# real orthonormal basis of token span
Bm=np.hstack([Vt.real,Vt.imag])
U,S,_=np.linalg.svd(Bm,full_matrices=False)
r=(S>1e-3*S[0]).sum()
Ub=U[:,:r]
print("token-span dim",r)
def coef(vec):
    # least squares coefficients in eigenbasis (complex), return abs
    c,res,rk,sv=np.linalg.lstsq(Vt,vec.astype(complex),rcond=None)
    return np.abs(c)*np.linalg.norm(Vt,axis=0)
qs={};ks={}
for j in (0,1,2,4):
    a,b,_,_=head(0,j)
    Ul,Sl,Vl=np.linalg.svd(a.T@b); qs[j]=Ul[:,0]; ks[j]=Vl[0]
print("fraction of vec energy in token span (eig span), and loading by eigen index (|coef|*|vec|):")
for j in (0,1,2,4):
    for nm,v in (("q",qs[j]),("k",ks[j])):
        print("L0H%d %s in-span %.2f"%(j,nm,np.linalg.norm(Ub.T@v)**2), coef(v)[:16])
_,S5,V5=np.linalg.svd(head(0,5)[3]@head(0,5)[2])
for i in (0,1):
    v=V5[i]; print("L0H5 OV in-dir %d in-span %.2f"%(i,np.linalg.norm(Ub.T@v)**2), coef(v)[:16])
# also: what token-eigen directions are the reads of L0H1/H2/H4 values and L0H0 values
for j in (0,1,2,4,5):
    Wv_=head(0,j)[2]
    print("L0H%d Wv energy in span %.3f"%(j,np.linalg.norm(Wv_@Ub)**2/np.linalg.norm(Wv_)**2))
# the embedding span energy fraction of ln1-scaled read matrices of layer 0 overall
R=np.vstack([head(0,j)[i] for j in range(6) for i in (0,1,2)])
print("layer0 read-stack energy in token-span (dim %d, rand %.3f): %.3f"%(r,r/384,np.linalg.norm(R@Ub)**2/np.linalg.norm(R)**2))
```