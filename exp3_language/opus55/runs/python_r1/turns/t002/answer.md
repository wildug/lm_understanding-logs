```python
import numpy as np
np.set_printoptions(linewidth=200, precision=2, suppress=True)
fn=np.linalg.norm
s3=np.linalg.svd(W['W_proj.3'],compute_uv=False); print('W_proj.3 sv 0..40',np.round(s3[:40],1))
so=np.linalg.svd(W['W_o.3'],compute_uv=False); print('W_o.3 sv 0..20',np.round(so[:20],1))
for nm in ['W_fc.0','W_proj.0','W_o.0','W_k.1','W_q.1','W_fc.1']:
    s=np.linalg.svd(W[nm],compute_uv=False); print(nm,'sv 0..40',np.round(s[:40],1))
w0=W['ln1_w.0']; print('ln1_w.0 hist',np.histogram(w0,bins=[0,0.05,0.1,0.2,0.3,0.5,0.7,0.9,1.2])[0])
print('ln2_w.0 hist',np.histogram(W['ln2_w.0'],bins=[0,0.2,0.5,0.8,1.0,1.2,1.4,1.7])[0])
print('== per head: norms of Wq,Wk (ln-scaled), bias-driven key-only term ==')
for l in range(4):
    w=W[f'ln1_w.{l}']; b=W[f'ln1_b.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        Wq=W[f'W_q.{l}'][s]; Wk=W[f'W_k.{l}'][s]; Wv=W[f'W_v.{l}'][s]
        qb=Wq@b; kb=Wk@b
        keyonly=(Wk*w).T@qb/8  # vector in normalized-x space giving key-only score
        qryonly=(Wq*w).T@kb/8
        QK=(Wq*w).T@(Wk*w)/8
        print(f'L{l}H{j} |Wq*w|={fn(Wq*w):.2f} |Wk*w|={fn(Wk*w):.2f} |Wv*w|={fn(Wv*w):.2f} |qb|={fn(qb):.2f} |kb|={fn(kb):.2f} |keyonly|={fn(keyonly):.2f} |QK/8|={fn(QK):.2f} specQK/8 top3',np.round(np.linalg.svd(QK,compute_uv=False)[:3],2))
# K-composition matrices: eigenvalue positivity of QK_l2 @ OV_l1 (key reads output of earlier head)
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    Wq=W[f'W_q.{l}'][s]*w; Wk=W[f'W_k.{l}'][s]*w; Wv=W[f'W_v.{l}'][s]*w; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
print('== positivity of K-composition circuit eig(QK_l1h @ OV_L0h) for L0H0, L0H4 ==')
for l2 in [1,2]:
    for j2 in range(6):
        Wq,Wk,_,_=hd(l2,j2)
        line=f'L{l2}H{j2}'
        for j1 in [0,1,3,4,5]:
            _,_,Wv,Wo=hd(0,j1)
            M=(Wk@Wo)@(Wv@Wq.T)  # 64x64 same nonzero eig as Wq^T Wk Wo Wv
            ev=np.linalg.eigvals(M)
            line+=f' L0H{j1}: pos={ev.real.sum()/abs(ev).sum():.2f}'
        print(line)
```