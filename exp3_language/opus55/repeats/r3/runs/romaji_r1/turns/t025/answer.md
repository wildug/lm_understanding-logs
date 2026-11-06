```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
Fc=W['W_fc.0']*w2
cols=[]
for a in range(6):
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    u,s,_=np.linalg.svd(OV); cols.append(u[:,s>0.1])
C=np.linalg.qr(np.hstack(cols))[0]
Fr=Fc-Fc@C@C.T
Tm=np.linalg.svd(Fr,full_matrices=False)[2][:25].T
OV3=W['W_o.0'][:,192:256]@(W['W_v.0'][192:256]*w0)
def M(l,h):
    w=W[f'ln1_w.{l}']; s=slice(64*h,64*h+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
forms={}
forms['ind33']=Tm.T@M(3,3)@OV3@Tm
forms['pm33']=Tm.T@OV3.T@M(3,3)@OV3@Tm
for h in range(6): forms[f'dup1{h}']=Tm.T@M(1,h)@Tm
for h in range(6): forms[f'pm1{h}']=Tm.T@OV3.T@M(1,h)@OV3@Tm
for k,v in forms.items():
    S=(v+v.T)/2; A=(v-v.T)/2
    print(k, 'sym/asym %.2f'%(np.linalg.norm(S)/np.linalg.norm(A)), 'cond', round(np.linalg.cond(v),1))
def eigdirs(A,B):
    ev,evec=np.linalg.eig(np.linalg.solve(A,B))
    evec=np.real(evec); evec/=np.linalg.norm(evec,axis=0)
    return ev,evec
pairs=[('ind33','dup10'),('ind33','dup11'),('ind33','dup15'),('pm33','dup10'),('ind33','pm33')]
E={p:eigdirs(forms[p[0]],forms[p[1]]) for p in pairs}
for p in pairs[1:]:
    c=np.abs(E[pairs[0]][1].T@E[p][1])
    print(p, 'imag eig frac', round(float(np.mean(np.abs(np.imag(E[p][0]))>1e-6)),2), ' best match cos per dir', np.round(np.sort(c.max(1))[::-1],2))
```