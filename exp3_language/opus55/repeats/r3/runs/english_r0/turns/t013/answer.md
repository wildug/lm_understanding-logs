```python
import numpy as np
hs=lambda j: slice(64*j,64*j+64)
def QK(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*d).T@(W[f'W_k.{l}'][s]*d)
def OV(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*d)
def Vread(l,j,k):
    s=hs(j); d=W[f'ln1_w.{l}']; return np.linalg.svd(W[f'W_v.{l}'][s]*d)[2][:k].T
B=np.hstack([Vread(0,j,3) for j in [0,1,4,5]])
ub,sb,_=np.linalg.svd(B); print('broad V-read union sv',np.round(sb,2))
Bb=ub[:,:6]
# output subspace of broad heads
O=np.hstack([np.linalg.svd(OV(0,j))[0][:,:3] for j in [0,1,4,5]])
uo,so,_=np.linalg.svd(O); print('broad OV-out union sv',np.round(so,2)); Ob=uo[:,:6]
T=np.linalg.svd(W['W_v.0'][hs(2)]*W['ln1_w.0'])[2][:25].T
print('overlap broad Vread vs 0.2 Vread(T):',np.round(np.linalg.svd(Bb.T@T,compute_uv=False),2))
print('overlap broad Vread vs broad OVout:',np.round(np.linalg.svd(Bb.T@Ob,compute_uv=False),2))
A2=QK(0,2); u2,s2,v2=np.linalg.svd(A2); 
print('overlap broad Vread vs 0.2 QK q-side top20:',np.round(np.linalg.svd(Bb.T@u2[:,:20],compute_uv=False),2))
for l in [1,2,3]:
    for j in range(6):
        s=hs(j); d=W[f'ln1_w.{l}']
        Q=W[f'W_q.{l}'][s]*d; K=W[f'W_k.{l}'][s]*d
        fq_B=np.linalg.norm(Q@Bb)**2/np.linalg.norm(Q)**2; fk_O=np.linalg.norm(K@Ob)**2/np.linalg.norm(K)**2
        fq_O=np.linalg.norm(Q@Ob)**2/np.linalg.norm(Q)**2; fk_B=np.linalg.norm(K@Bb)**2/np.linalg.norm(K)**2
        fq_T=np.linalg.norm(Q@T)**2/np.linalg.norm(Q)**2; fk_T=np.linalg.norm(K@T)**2/np.linalg.norm(K)**2
        # bilinear q in B, k in O
        bil=np.linalg.norm(Bb.T@QK(l,j)@Ob)/np.linalg.norm(QK(l,j))
        bil2=np.linalg.norm(Ob.T@QK(l,j)@Ob)/np.linalg.norm(QK(l,j))
        bil3=np.linalg.norm(T.T@QK(l,j)@Ob)/np.linalg.norm(QK(l,j))
        print(f'L{l}H{j} q:B {fq_B:.2f} O {fq_O:.2f} T {fq_T:.2f} | k:B {fk_B:.2f} O {fk_O:.2f} T {fk_T:.2f} | QK B->O {bil:.2f} O->O {bil2:.2f} T->O {bil3:.2f}')
print('baselines 6/384',6/384,'25/384',25/384)
```