<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
H=6;hd=64
g0=W['ln1_w.0']
print('ln1_w.0 sorted top', np.round(np.sort(g0)[::-1][:20],2))
print('ln1_w.0 hist', np.histogram(g0,bins=10)[0], np.round(np.histogram(g0,bins=10)[1],2))
print('ln1_b.0 top abs', np.round(np.sort(np.abs(W['ln1_b.0']))[::-1][:10],3))
vecs={}
for j in range(H):
    s=slice(j*hd,(j+1)*hd)
    Wq=W['W_q.0'][s]*g0; Wk=W['W_k.0'][s]*g0; Wv=W['W_v.0'][s]*g0; Wo=W['W_o.0'][:,s]
    QK=Wq.T@Wk/8; OV=Wo@Wv
    U,S,Vt=np.linalg.svd(QK); 
    vecs[(j,'qu')]=U[:,0]; vecs[(j,'kv')]=Vt[0]
    U2,S2,V2=np.linalg.svd(OV)
    vecs[(j,'ovin1')]=V2[0]; vecs[(j,'ovin2')]=V2[1]
    vecs[(j,'ovout1')]=U2[:,0]; vecs[(j,'ovout2')]=U2[:,1]
keys=list(vecs.keys())
# cos among key-side vectors and OV input vectors
def cs(a,b): return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
for j in range(H):
    print(j,'q·k',round(cs(vecs[(j,'qu')],vecs[(j,'kv')]),2),
          'k·ovin1',round(cs(vecs[(j,'kv')],vecs[(j,'ovin1')]),2),
          'q·ovin1',round(cs(vecs[(j,'qu')],vecs[(j,'ovin1')]),2),
          'k·ovin2',round(cs(vecs[(j,'kv')],vecs[(j,'ovin2')]),2))
print('key-vec cos matrix')
M=np.array([[abs(cs(vecs[(a,'kv')],vecs[(b,'kv')])) for b in range(H)] for a in range(H)]);print(np.round(M,2))
print('query-vec cos matrix')
M=np.array([[abs(cs(vecs[(a,'qu')],vecs[(b,'qu')])) for b in range(H)] for a in range(H)]);print(np.round(M,2))
print('ovin1 cos matrix')
M=np.array([[abs(cs(vecs[(a,'ovin1')],vecs[(b,'ovin1')])) for b in range(H)] for a in range(H)]);print(np.round(M,2))
print('ovout1 cos matrix')
M=np.array([[abs(cs(vecs[(a,'ovout1')],vecs[(b,'ovout1')])) for b in range(H)] for a in range(H)]);print(np.round(M,2))
# top eigenvectors of G0
G=sum(((W[f'W_{n}.0']*g0).T@(W[f'W_{n}.0']*g0)) for n in ['q','k','v'])+ (W['W_fc.0']*g0).T@(W['W_fc.0']*g0)
e,V=np.linalg.eigh(G); print('G0 eig top', np.round(e[::-1][:40],1))
EOF=0
```