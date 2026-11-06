```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wq3,Wk3,Wv3,Wo3=hp(0,3)
_,S,Vt=np.linalg.svd(np.vstack([Wq3,Wk3])); Ps=Vt[:24].T
print('L0H3 qk-input sv', S[:30].round(2))
B=Ps.T@(Wq3.T@Wk3/8)@Ps
ev,evec=np.linalg.eig(B)
order=np.argsort(-np.abs(ev))
planes=[]
used=set()
for i in order:
    if i in used: continue
    e=ev[i]; v=evec[:,i]
    if abs(e.imag)>1e-9:
        # find conjugate
        jc=[k for k in order if k not in used and k!=i and abs(ev[k]-np.conj(e))<1e-6][0]; used.add(jc)
        Q,_=np.linalg.qr(np.stack([v.real,v.imag],1)); planes.append((abs(e),np.degrees(np.angle(e)),Ps@Q))
    else:
        planes.append((abs(e),0 if e.real>0 else 180,Ps@(v.real/np.linalg.norm(v.real))[:,None]))
    used.add(i)
for j in [5,1,2,4,0]:
    Wq,Wk,Wv,Wo=hp(0,j)
    U,S,Vvt=np.linalg.svd(Wo@Wv)
    U2,S2,Vt2=np.linalg.svd(Wq.T@Wk)
    print(f'L0H{j}')
    for name,vec in [('v0',Vvt[0]),('v1',Vvt[1]),('q0',U2[:,0]),('k0',Vt2[0])]:
        print('   ',name, ' '.join(f'[{m:.2f}/{a:.0f}]{np.linalg.norm(Pl.T@vec)**2:.2f}' for m,a,Pl in planes[:14]))
```