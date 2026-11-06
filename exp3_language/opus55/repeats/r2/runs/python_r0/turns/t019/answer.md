```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
A=np.concatenate([W['W_v.0'][S(1)],W['W_v.0'][S(5)]],0)
_,_,Vt=np.linalg.svd(A); T=Vt[:27].T
PT=np.eye(384)-T@T.T
B=np.concatenate([W['W_q.0'][S(5)],W['W_k.0'][S(5)],W['W_q.0'][S(1)],W['W_k.0'][S(1)]],0)@PT
_,sb,Vb=np.linalg.svd(B); P=Vb[:40].T
for j in range(6):
    Wq,Wk,Wv=W['W_q.0'][S(j)],W['W_k.0'][S(j)],W['W_v.0'][S(j)]
    QK=Wq.T@Wk
    # key token part: QK @ T  (384 x 27): which token directions keys respond to
    KT=QK@T; s=np.linalg.svd(KT,compute_uv=False)
    QT=T.T@QK; s2=np.linalg.svd(QT,compute_uv=False)
    TT=T.T@QK@T; s3=np.linalg.svd(TT,compute_uv=False)
    print(f'L0H{j} key-token sv {s[:6]} | query-token sv {s2[:6]} | TT sv {s3[:6]}')
# same for L0 head V token reading: rank
for j in range(6):
    s=np.linalg.svd(W['W_v.0'][S(j)]@T,compute_uv=False); print(f'L0H{j} V-token sv', s[:27].round(2))
```