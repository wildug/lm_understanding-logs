<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def parts(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    q=W[f'W_q.{l}'][s]*g1; k=W[f'W_k.{l}'][s]*g1; v=W[f'W_v.{l}'][s]*g1; o=W[f'W_o.{l}'][:,s]
    return q,k,v,o
def cos(a,b): return float((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b))
for l in range(1,4):
    QKs=[];OVs=[]
    for j in range(6):
        q,k,v,o=parts(l,j); QKs.append(q.T@k); OVs.append(o@v)
    print("layer",l,"QK cos matrix"); 
    print(np.array([[cos(QKs[a],QKs[b]) for b in range(6)] for a in range(6)]))
    print("layer",l,"OV cos matrix");
    print(np.array([[cos(OVs[a],OVs[b]) for b in range(6)] for a in range(6)]))
# cross-layer similarity of QK of L1 heads with L2, L3
Q1=[ (lambda p:(p[0].T@p[1]))(parts(1,j)) for j in range(6)]
for l in (2,3):
    print("L1 vs L%d QK cos"%l)
    print(np.array([[cos(Q1[a],(lambda p:(p[0].T@p[1]))(parts(l,b))) for b in range(6)] for a in range(6)]))
# L3H3 analysis
q,k,v,o=parts(3,3)
QK=q.T@k; S=(QK+QK.T)/2
w,V=np.linalg.eigh(S)
print("L3H3 sym QK eigs top pos:",w[::-1][:8].round(3)," top neg:",w[:5].round(3))
OV=o@v
uo,so,vto=np.linalg.svd(OV)
print("OV sv",so[:8])
# OV input subspace (top 20) overlap with QK symmetric positive eigvecs top 20
Vin=vto[:20].T; Pq=V[:,::-1][:,:20]
print("overlap OV-in(20) with QK pos eig (20):",np.linalg.norm(Vin.T@Pq)**2/20)
Uout=uo[:,:20]
print("overlap OV-out(20) with OV-in(20):",np.linalg.norm(Uout.T@Vin)**2/20)
# eigenvalues of OV for L3H3
ev=np.linalg.eigvals(OV); idx=np.argsort(-np.abs(ev))[:12]; print("OV eig",ev[idx].round(2))
```