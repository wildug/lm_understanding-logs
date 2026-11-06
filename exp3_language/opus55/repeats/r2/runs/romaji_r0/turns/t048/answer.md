```python
import numpy as np
copy=np.array([6.32,6.25,6.12,5.92,5.52,5.22,5.07,4.97,4.73,4.55,4.36,4.24,3.98,3.93,3.79,3.76,3.55,3.47,3.07,2.98,2.86,2.63,2.43])
read=np.array([22.4,21.7,20.9,19.7,19.5,19.3,18.7,18.4,18.1,17.1,16.8,16.4,15.1,14.7,14.1,13.3,12.6,12.3,12.1,11.4,10.9,8.7,8.2])
eng=np.array([17.5,9.6,6.8,6.6,5.9,5.8,5.8,5.0,5.0,3.8,3.3,3.1,2.6,2.1,2.1,1.8,1.5,1.5,1.3,1.3,1.2,0.8,0.6,0.35,0.18,0.18,0.09,0.09])
eng_copy=np.array([17.5,9.6,6.8,6.6,5.9,5.8,5.8,5.0,5.0,3.8,3.3,3.1,2.6,2.1,2.1,1.8,1.5,1.5,1.3,1.3,1.2,0.8,0.6])
rom=np.array([20,9.6,8.8,8.8,8,7,4.8,4,4,4,3.2,2.4,2,1.6,1.2,1.2,1.2,0.8,0.8,0.8,0.64,0.5,0.24,0.24])
rom_copy=np.array([20,9.6,8.8,8.8,8,7,4.8,4,4,4,3.2,2.4,2,1.6,1.2,1.2,1.2,0.8,0.8,0.8,0.64,0.24,0.24])
py=np.array([17,9,6.5,6,5.5,5.5,5,5,4.5,4,3,3,3,2.5,2.3,2.2,2,1.5,1.3,1.2,1.0,1.0,0.9,0.8,0.7,0.35,0.3,0.2]) # incl newline 3%
def fit(obs,f):
    x=np.log(f); y=np.log(obs); A=np.vstack([np.ones_like(x),x]).T
    b,res,*_=np.linalg.lstsq(A,y,rcond=None); pred=A@b
    return b[1], np.sqrt(np.mean((y-pred)**2)), np.exp(pred)
def interl(f):
    f=np.sort(f)[::-1]; P=np.diag(f)-np.outer(f,f)/f.sum()
    ev=np.sort(np.linalg.eigvalsh(P))[::-1]; return ev[:-1]
print('copy fits: eng alpha %.3f rmse %.4f'%fit(copy,eng_copy)[:2], '| rom alpha %.3f rmse %.4f'%fit(copy,rom_copy)[:2])
le=interl(eng)[:23]; lr=interl(rom)[:23]
print('readout fits (interlaced): eng alpha %.3f rmse %.4f'%fit(read,le)[:2], '| rom alpha %.3f rmse %.4f'%fit(read,lr)[:2])
print('python copy (top23 excl newline?)', fit(copy,np.sort(py)[::-1][:23])[:2], 'readout', fit(read,interl(py)[:23])[:2])
a,r,p=fit(read,le); print('eng pred read',p.round(1)); a,r,p=fit(read,lr); print('rom pred read',p.round(1)); print('obs',read)
a,r,p=fit(copy,eng_copy); print('eng pred copy',p.round(2)); a,r,p=fit(copy,rom_copy); print('rom pred copy',p.round(2)); print('obs',copy)
print('eng interl extras',interl(eng)[23:].round(3),' rom interl extras',interl(rom)[23:].round(3))
```