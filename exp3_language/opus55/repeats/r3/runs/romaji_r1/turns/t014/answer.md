```python
import numpy as np
w0=W['ln1_w.0']; w2=W['ln2_w.0']
OV5=W['W_o.0'][:,320:384]@(W['W_v.0'][320:384]*w0)
u5,s5,vt5=np.linalg.svd(OV5); U5=u5[:,:2]; P=vt5[:2]
Fc=W['W_fc.0']*w2
u,s,vt=np.linalg.svd(Fc)
for i in range(6):
    # overlap of input singular vector with U5 plane, with P-plane-in-residual (P*w0 dir), and with each L0 head OV column space
    ovs=[]
    for a in range(6):
        sa=slice(64*a,64*a+64)
        OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
        ua,sa_,_=np.linalg.svd(OV); k=(sa_>0.3*sa_[0]).sum()
        ovs.append(np.linalg.norm(ua[:,:k].T@vt[i])**2)
    Pr=np.linalg.qr((P*w0).T)[0]
    print(i,'sv %.1f'%s[i],' in U5: %.2f'%np.linalg.norm(U5.T@vt[i])**2,' in Pres: %.2f'%np.linalg.norm(Pr.T@vt[i])**2,' in head OV spaces',np.round(ovs,2))
print('energy of Fc rows in U5 plane: %.3f (rand %.4f)'%(np.linalg.norm(Fc@U5)**2/np.linalg.norm(Fc)**2,2/384))
print('energy of Fc rows in Pres plane: %.3f'%(np.linalg.norm(Fc@np.linalg.qr((P*w0).T)[0])**2/np.linalg.norm(Fc)**2))
```