```python
import numpy as np
hd=64
def qk_ov(l,j):
    s_=slice(j*hd,(j+1)*hd); g=W[f'ln1_w.{l}']
    q=W[f'W_q.{l}'][s_]*g; k=W[f'W_k.{l}'][s_]*g; v=W[f'W_v.{l}'][s_]*g; o=W[f'W_o.{l}'][:,s_]
    return q.T@k/8, o@v
for j in (3,0,1):
    QK,OV=qk_ov(0,j)
    ev=np.linalg.eigvals(QK)
    idx=np.argsort(-np.abs(ev))[:30]
    print("L0H",j)
    print(" mod",np.round(np.abs(ev[idx]),3))
    print(" phase(deg)",np.round(np.degrees(np.angle(ev[idx])),0))
# which L0 heads write to massive dims
massive=[21,39,58,99,184,383]
for j in range(6):
    QK,OV=qk_ov(0,j)
    u,s,vt=np.linalg.svd(OV)
    print("L0H",j,"out-dir top1 massive coords",np.round(u[massive,0],2),"| norm frac in massive",np.round((u[massive,0]**2).sum(),2),"sv",np.round(s[:3],1))
    print("   in-dir top1 top coords",np.argsort(-np.abs(vt[0]))[:6],np.round(np.sort(-np.abs(vt[0]))[:6],2))
# massive dim contribution to head outputs per layer: column norm of OV rows
for l in range(4):
    for j in range(6):
        QK,OV=qk_ov(l,j)
        tot=np.linalg.norm(OV); m=np.linalg.norm(OV[massive,:])
        print(l,j,"frac OV energy in massive dims %.2f"%(m/tot)," row21 %.2f"%(np.linalg.norm(OV[21])/tot),end=' | ')
    print()
```