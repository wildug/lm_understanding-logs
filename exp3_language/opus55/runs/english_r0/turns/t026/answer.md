```python
import numpy as np
hd=64
w0=W['ln1_w.0']
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def sub(M,k):
    U,S,Vt=np.linalg.svd(M); return Vt[:k].T
s2=slice(128,192)
P=np.linalg.svd(np.hstack([sub(W['W_q.0'][s2]*w0,24),sub(W['W_k.0'][s2]*w0,24)]))[0][:,:24]
T=sub(OV(0,2),30)
O2out=np.linalg.svd(OV(0,2))[0][:,:24]
Uu=np.linalg.svd(np.hstack([np.linalg.svd(OV(0,h))[0][:,:2] for h in [0,1,3,4,5]]))[0][:,:3]
F=W['W_fc.0']*W['ln2_w.0']
nf=np.linalg.norm(F,axis=1); sel=nf>1.5
Fs=F[sel]
B=np.hstack([P,T,O2out,Uu]); Q,_=np.linalg.qr(B)
print('frac of active-neuron energy in span(P,T,O2,u) dim',Q.shape[1], np.linalg.norm(Fs@Q)**2/np.linalg.norm(Fs)**2)
for nm,Bm in [('P',P),('T',T),('O2',O2out),('u',Uu)]:
    print(nm, np.linalg.norm(Fs@Bm)**2/np.linalg.norm(Fs)**2)
# residual input subspace of active neurons
U,S,Vt=np.linalg.svd(Fs); 
R=Vt[:60].T
print('principal cos of active-MLP0 top60 with span(P,T,O2,u)',np.round(np.linalg.svd(Q.T@R,compute_uv=False),2))
```