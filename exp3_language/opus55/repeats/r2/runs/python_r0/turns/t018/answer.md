```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
A=np.concatenate([W['W_v.0'][S(1)],W['W_v.0'][S(5)]],0)
_,_,Vt=np.linalg.svd(A); T=Vt[:27].T
PT=np.eye(384)-T@T.T
B=np.concatenate([W['W_q.0'][S(5)],W['W_k.0'][S(5)],W['W_q.0'][S(1)],W['W_k.0'][S(1)]],0)@PT
_,sb,Vb=np.linalg.svd(B); print('pos-candidate sv', sb[:60].round(2))
P=Vb[:40].T
R=np.eye(384)-T@T.T-P@P.T
for j in range(6):
    Wq,Wk,Wv=W['W_q.0'][S(j)],W['W_k.0'][S(j)],W['W_v.0'][S(j)]
    QK=Wq.T@Wk; tot=np.linalg.norm(QK)**2
    blk={}
    for a,Pa in [('T',T),('P',P),('R',None)]:
        for b,Pb in [('T',T),('P',P),('R',None)]:
            Ma=Pa if Pa is not None else None
            QA=(T@T.T if a=='T' else P@P.T if a=='P' else R)
            KB=(T@T.T if b=='T' else P@P.T if b=='P' else R)
            blk[a+b]=np.linalg.norm(QA@QK@KB)**2/tot
    vT=np.linalg.norm(Wv@T)**2/np.linalg.norm(Wv)**2; vP=np.linalg.norm(Wv@P)**2/np.linalg.norm(Wv)**2
    print(f'L0H{j} QK(q,k) blocks:', {k:round(v,2) for k,v in blk.items()}, f' V: T{vT:.2f} P{vP:.2f}')
```