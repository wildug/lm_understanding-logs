```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
hm={j:headmats(0,j) for j in range(6)}
fc=W['W_fc.0']*W['ln2_w.0']; pj=W['W_proj.0']
for l in range(4):
    cn=np.linalg.norm(W[f'W_proj.{l}'],axis=0); rn=np.linalg.norm(W[f'W_fc.{l}'],axis=1)
    print('layer',l,'proj col norm hist', np.histogram(cn,bins=[0,0.2,0.5,1,1.5,2,3,5,100])[0], ' fc row norm pct', np.percentile(rn,[10,50,90]).round(2))
group=[1228,1501,355,706]
f=fc[group].mean(0)
for j in range(6):
    OV=hm[j][3]@hm[j][2]
    U,S,Vt=np.linalg.svd(OV)
    out=U[:,:5]
    print('L0H',j,'cos of group input with head output top dirs', np.round(np.abs(out.T@f)/np.linalg.norm(f),2).tolist(), 'frac', round(float(np.linalg.norm(out.T@f)**2/np.linalg.norm(f)**2),2))
# how many neurons share this input direction
cos=fc@f/np.linalg.norm(fc,axis=1)/np.linalg.norm(f)
print('neurons with cos>0.8 to group input:', int((cos>0.8).sum()), ' <-0.8:', int((cos<-0.8).sum()))
```