```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
w=W['ln1_w.0']
Wq=W['W_q.0']*w; Wk=W['W_k.0']*w
QK={j:Wq[S(j)].T@Wk[S(j)] for j in range(6)}
def planes(M,n):
    ev,V=np.linalg.eig(M); idx=np.argsort(-np.abs(ev))
    out=[];seen=[]
    for i in idx:
        e=ev[i]
        if any(np.isclose(e,np.conj(s)) for s in seen): continue
        seen.append(e)
        v=V[:,i]
        if abs(e.imag)>1e-6: B=np.stack([v.real,v.imag],1)
        else: B=v.real[:,None]
        B,_=np.linalg.qr(B)
        out.append((e,B))
        if len(out)>=n: break
    return out
P1=planes(QK[1],8); P5=planes(QK[5],10); P2=planes(QK[2],4); P3=planes(QK[3],4)
for name,P in [('H1',P1),('H5',P5),('H2',P2),('H3',P3)]:
    print(name,[f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e,B in P])
print('overlap H1 planes (rows) vs H5 planes (cols): max principal cosine')
for e1,B1 in P1:
    row=[]
    for e5,B5 in P5:
        row.append(np.linalg.svd(B1.T@B5,compute_uv=False)[0])
    print(f'{abs(e1):.2f}@{np.degrees(np.angle(e1)):.0f}', np.round(row,2))
# Also how the restricted matrices of H5 look in H1's top plane basis
B=P1[0][1]
for j in range(6):
    print(j, (B.T@QK[j]@B).round(3).tolist())
```