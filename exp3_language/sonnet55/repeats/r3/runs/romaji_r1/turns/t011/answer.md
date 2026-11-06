<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
H=6;hd=64
g=W['ln1_w.0']
def mats(j,l=0):
    s=slice(j*hd,(j+1)*hd)
    gg=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*gg; Wk=W[f'W_k.{l}'][s]*gg; Wv=W[f'W_v.{l}'][s]*gg; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
Wq,Wk,Wv,Wo=mats(3)
QK=Wq.T@Wk/8; OV=Wo@Wv
U,S,Vt=np.linalg.svd(QK); Uo,So,Vo=np.linalg.svd(OV)
B=np.hstack([Vt[:28].T,Vo[:24].T,U[:28].T if False else U[:,:28]])
Ub,Sb,_=np.linalg.svd(B,full_matrices=False)
S27=Ub[:,:27]
print('H3 in S27: q',np.linalg.norm(S27.T@Wq.T)**2/np.linalg.norm(Wq)**2,'k',np.linalg.norm(S27.T@Wk.T)**2/np.linalg.norm(Wk)**2)
print('random 27-dim baseline',27/384)
for l in [0]:
  for j in range(H):
    Wq,Wk,Wv,Wo=mats(j,l)
    f=lambda A: np.linalg.norm(A@S27)**2/np.linalg.norm(A)**2   # A rows read x
    # signal-weighted: use top singular vectors of reading matrices
    def sigfrac(A,r):
        u,s,vt=np.linalg.svd(A,full_matrices=False); V=vt[:r]
        return (np.linalg.norm(V@S27)**2/r)
    print(f'L0H{j} read frac in S27: q {f(Wq):.2f} k {f(Wk):.2f} v {f(Wv):.2f} | top-5 dirs q {sigfrac(Wq,5):.2f} k {sigfrac(Wk,5):.2f} v {sigfrac(Wv,5):.2f}  out(o) {np.linalg.norm(S27.T@Wo)**2/np.linalg.norm(Wo)**2:.2f}')
# MLP0 reading and writing
Wfc=W['W_fc.0']*g
print('MLP0 fc reads frac in S27', np.linalg.norm(Wfc@S27)**2/np.linalg.norm(Wfc)**2)
print('MLP0 proj writes frac in S27', np.linalg.norm(S27.T@W['W_proj.0'])**2/np.linalg.norm(W['W_proj.0'])**2)
# whole reading matrix signal subspace
R=np.vstack([W['W_q.0']*g,W['W_k.0']*g,W['W_v.0']*g,W['W_fc.0']*g])
u,s,vt=np.linalg.svd(R,full_matrices=False)
for r in [10,20,30,40,60]:
    print(r,'top-r reading dims overlap with S27',np.linalg.norm(vt[:r]@S27)**2/r)
np.save('/tmp/S27.npy',S27)
```