```python
import numpy as np
np.set_printoptions(linewidth=220,suppress=True)
lw=W['ln1_w.0']; l2w=W['ln2_w.0']
cols={}
cols['ln1w0']=lw; cols['ln2w0']=l2w; cols['ln1w1']=W['ln1_w.1']
cols['qH2']=np.linalg.norm(W['W_q.0'][128:192],axis=0)
cols['vH2']=np.linalg.norm(W['W_v.0'][128:192],axis=0)
cols['vU']=np.linalg.norm(np.concatenate([W['W_v.0'][64*j:64*j+64] for j in [0,1,4,5]]),axis=0)
cols['fc0']=np.linalg.norm(W['W_fc.0'],axis=0)
cols['oH2']=np.linalg.norm(W['W_o.0'][:,128:192],axis=1)
cols['oU']=np.linalg.norm(np.concatenate([W['W_o.0'][:,64*j:64*j+64] for j in [0,1,4,5]],1),axis=1)
cols['proj0']=np.linalg.norm(W['W_proj.0'],axis=1)
names=list(cols)
A=np.stack([cols[n] for n in names],1)
print('corr matrix'); print(names); print(np.round(np.corrcoef(A.T),2))
order=np.argsort(-lw)
print('top dims by ln1_w.0'); 
for d in order[:60]: print(d, np.round(A[d],2))
print('bottom'); 
for d in order[-15:]: print(d, np.round(A[d],2))
print('median row',np.round(np.median(A,0),2))
```