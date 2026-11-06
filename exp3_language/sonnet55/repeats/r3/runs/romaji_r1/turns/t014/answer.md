<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=200,suppress=True)
hd=64;H=6
g0=W['ln1_w.0']
def mats(j,l=0):
    s=slice(j*hd,(j+1)*hd);gg=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*gg;Wk=W[f'W_k.{l}'][s]*gg;Wv=W[f'W_v.{l}'][s]*gg;Wo=W[f'W_o.{l}'][:,s]
    return Wq.T@Wk/8, Wo@Wv
QK,OV=mats(3)
U,S,Vt=np.linalg.svd(QK);Uo,So,Vo=np.linalg.svd(OV)
B=np.hstack([Vt[:28].T,Vo[:24].T,U[:,:28]]);Ub,Sb,_=np.linalg.svd(B,full_matrices=False)
for dimS in [24,27,30]:
    S_=Ub[:,:dimS]
    for j in [0,3]:
        QKj,OVj=mats(j)
        M=S_.T@QKj@S_; O=S_.T@OVj@S_
        ev=np.linalg.eigvals((M+M.T)/2)
        print(f'dim{dimS} H{j} QK: tr/fro {np.trace(M)/np.linalg.norm(M):.2f} sym-frac {np.linalg.norm((M+M.T)/2)**2/np.linalg.norm(M)**2:.2f} eig+ {np.sum(ev[ev>0]):.2f} eig- {np.sum(ev[ev<0]):.2f}  | OV(in S->S) tr/fro {np.trace(O)/np.linalg.norm(O):.2f} frac of OV energy in S->S {np.linalg.norm(O)**2/np.linalg.norm(OVj)**2:.2f}')
# for H3: eigenvalues of sym part
S_=Ub[:,:27];M=S_.T@QK@S_
ev=np.sort(np.linalg.eigvalsh((M+M.T)/2));print('H3 sym eig',np.round(ev,3))
ev2=np.linalg.eigvals(M);print('H3 M eig (real parts)',np.round(np.sort(ev2.real),3))
O=S_.T@OV@S_;print('H3 OV eig real parts',np.round(np.sort(np.linalg.eigvals(O).real),2))
```