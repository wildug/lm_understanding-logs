```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wq3,Wk3,Wv3,Wo3=hp(0,3)
B3=Wq3.T@Wk3/8
_,S,Vt=np.linalg.svd(np.vstack([Wq3,Wk3])); Ps=Vt[:24].T
Bp=Ps.T@B3@Ps
ev,evec=np.linalg.eig(Bp)
order=np.argsort(-np.abs(ev)); planes=[]; used=set()
for i in order:
    if i in used or ev[i].imag<=1e-9: 
        used.add(i); continue
    jc=[k for k in order if k not in used and k!=i and abs(ev[k]-np.conj(ev[i]))<1e-6]
    if not jc: continue
    used.add(jc[0]); used.add(i)
    Q,_=np.linalg.qr(np.stack([evec[:,i].real,evec[:,i].imag],1)); planes.append(Ps@Q)
planes=planes[:9]
# reference orientation from L0H3
ref=[]
for Q in planes:
    b=Q.T@B3@Q; ref.append(np.sign((b[1,0]-b[0,1])/2))
print('L0H3 plane blocks (cos,sin,|sym-nonrot|):')
def desc(B):
    out=[]
    for Q,sg in zip(planes,ref):
        b=Q.T@B@Q; a=(b[0,0]+b[1,1])/2; s=sg*(b[1,0]-b[0,1])/2; rest=np.linalg.norm(b-np.array([[a,-sg*s],[sg*s,a]]))
        ang=np.degrees(np.arctan2(s,a)); mag=np.hypot(a,s)
        out.append(f'{mag:.3f}@{ang:4.0f}')
    return ' '.join(out)
for l in range(4):
    for j in range(H):
        Wq,Wk,Wv,Wo=hp(l,j); B=Wq.T@Wk/8
        print(f'L{l}H{j}', desc(B))
```