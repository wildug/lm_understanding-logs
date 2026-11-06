```python
import numpy as np
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def hh(l,j):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*lw)@P, (W[f'W_k.{l}'][s]*lw)@P, (W[f'W_v.{l}'][s]*lw)@P, W[f'W_o.{l}'][:,s]
Q,K,V,O=hh(0,2); A=Q.T@K/8
ev,vec=np.linalg.eig(A)
o=np.argsort(-np.abs(ev))
planes=[];seen=[]
for i in o[:30]:
    e=ev[i]
    if e.imag<-1e-9: continue
    if abs(e.imag)<1e-9:
        b=np.real(vec[:,i])[:,None]; b/=np.linalg.norm(b); planes.append((e,b)); continue
    B=np.stack([vec[:,i].real,vec[:,i].imag],1); B,_=np.linalg.qr(B); planes.append((e,B))
print('planes from L0H2:',len(planes))
res={}
heads=[(l,j) for l in range(4) for j in range(6)]
hdr='head   '+' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):4.0f}' for e,B in planes[:14])
print(hdr)
for (l,j) in heads:
    Qh,Kh,_,_=hh(l,j); M=Qh.T@Kh/8
    row=[]
    for e,B in planes[:14]:
        m=B.T@M@B
        if B.shape[1]==2:
            ang=np.degrees(np.arctan2(m[1,0]-m[0,1],m[0,0]+m[1,1])); mag=np.hypot(m[1,0]-m[0,1],m[0,0]+m[1,1])/2
        else:
            ang=0 if m[0,0]>0 else 180; mag=abs(m[0,0])
        row.append(f'{mag:4.2f}@{ang:4.0f}')
    print(f'L{l}H{j}  ',' '.join(row))
```