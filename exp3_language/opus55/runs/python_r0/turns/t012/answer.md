```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T   # h-space positional basis
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
Pc=np.eye(384)-P@P.T
_,S2,Vt2=svd(Vs@Pc); T=Vt2[:27].T  # token basis (orthogonal to P)
for j in range(6):
    Q=g('W_q.0',j);K=g('W_k.0',j);V=g('W_v.0',j)
    M=Q.T@K  # h-space bilinear
    tot=np.linalg.norm(M)
    parts={'PP':P.T@M@P,'TT':T.T@M@T,'TP(qT,kP)':T.T@M@P,'PT(qP,kT)':P.T@M@T}
    s=' '.join(f'{k}:{np.linalg.norm(v)/tot:.2f}' for k,v in parts.items())
    MP=parts['PP']; ev=np.linalg.eigvals(MP); idx=np.argsort(-abs(ev))[:6]
    sa=np.linalg.norm(MP+MP.T)/np.linalg.norm(MP-MP.T)
    MT=parts['TT']; evt=np.linalg.eigvals(MT); idt=np.argsort(-abs(evt))[:4]
    print(f'L0H{j}',s,f'| PP sym/anti {sa:.2f} tr/n {np.trace(MP)/np.linalg.norm(MP):.2f} eig',' '.join(f'{abs(e):.1f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx]),
          f'| TT tr/n {np.trace(MT)/np.linalg.norm(MT):.2f} eig',' '.join(f'{abs(e):.1f}@{np.degrees(np.angle(e)):.0f}' for e in evt[idt]),
          f'| V on T {np.linalg.norm(V@T)/np.linalg.norm(V):.2f} on P {np.linalg.norm(V@P)/np.linalg.norm(V):.2f}')
```