```python
import numpy as np
copy=np.array([6.32,6.25,6.12,5.92,5.52,5.22,5.07,4.97,4.73,4.55,4.36,4.24,3.98,3.93,3.79,3.76,3.55,3.47,3.07,2.98,2.86,2.63,2.43])
read=np.array([22.4,21.7,20.9,19.7,19.5,19.3,18.7,18.4,18.1,17.1,16.8,16.4,15.1,14.7,14.1,13.3,12.6,12.3,12.1,11.4,10.9,8.7,8.2])
def fit(obs,f):
    x=np.log(f); y=np.log(obs); A=np.vstack([np.ones_like(x),x]).T
    b,res,*_=np.linalg.lstsq(A,y,rcond=None); pred=A@b
    return b[1], np.sqrt(np.mean((y-pred)**2)), np.exp(pred)
def interl(f):
    f=np.sort(f)[::-1]; P=np.diag(f)-np.outer(f,f)/f.sum()
    ev=np.sort(np.linalg.eigvalsh(P))[::-1]; return ev[:-1]
dists={
 'eng':[17.5,9.6,6.8,6.6,5.9,5.8,5.8,5.0,5.0,3.8,3.3,3.1,2.6,2.1,2.1,1.8,1.5,1.5,1.3,1.3,1.2,0.8,0.6,0.35,0.18,0.18,0.09,0.09],
 'rom_sp':[20,9.6,8.8,8.8,8,7,4.8,4,4,4,3.2,2.4,2,1.6,1.2,1.2,1.2,0.8,0.8,0.8,0.64,0.5,0.24,0.24],
 'rom_nosp':[12,11,11,10,8,6,5.5,5,5,4,4,3,2.5,2,2,2,1.5,1,1,1,0.8,0.6,0.3,0.3],
 'py':[17,3,9,6.5,6,5.5,5.5,5,5,4.5,4,3,3,3,2.5,2.3,2.2,1.5,1.3,1.2,1.0,1.0,0.9,0.8,0.7,0.35,0.3,0.2],
}
copied={'eng':lambda f: [x for x in f if x not in (0.35,)][:23], 'rom_sp':lambda f:[x for x in f if x!=0.5][:23],
        'rom_nosp':lambda f:[x for x in f if x!=0.6][:23], 'py':lambda f: sorted(f,reverse=True)[:23]}
for k,f in dists.items():
    f=np.array(sorted(f,reverse=True))
    c=np.array(sorted(copied[k](list(f)),reverse=True))
    ac,rc,pc=fit(copy,c)
    lam=interl(f)[:23]; ar,rr,pr=fit(read,lam)
    print(f'{k}: copy alpha {ac:.3f} rmse {rc:.4f}; read alpha {ar:.3f} rmse {rr:.4f}')
    print('   copy pred top5',pc[:5].round(2),' read pred top5',pr[:5].round(1), ' read pred last3', pr[-3:].round(1))
print('obs copy top5',copy[:5],' obs read top5',read[:5],' last3',read[-3:])
```