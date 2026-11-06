<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
H=6; hd=64
g0=W['ln1_w.0']; g2=W['ln2_w.0']
P=np.eye(384)-np.ones((384,384))/384
def OV(l,j):
    s_=slice(j*hd,(j+1)*hd); g=W[f'ln1_w.{l}']
    return W[f'W_o.{l}'][:,s_]@(W[f'W_v.{l}'][s_]*g)
Fc=(W['W_fc.0']*g2)@P   # 1536x384
print("MLP0 input reading: composition ratio with each L0 head OV, and energy fraction in E60 / pos / tok")
for j in range(H):
    U=OV(0,j); c=np.linalg.norm(Fc@U)/(np.linalg.norm(Fc)*np.linalg.norm(U))*np.sqrt(384)
    print("L0H%d ratio %.2f"%(j,c))
# E60, Ppos, Ptok
M0=np.vstack([W[f'W_{n}.0']*g0 for n in 'qkv'])@P
u,s,vt=np.linalg.svd(M0,full_matrices=False); E=vt[:60].T
q0=(W['W_q.0'][2*hd:3*hd]*g0)@P; k0=(W['W_k.0'][2*hd:3*hd]*g0)@P
def rs(M,r):
    u,s,vt=np.linalg.svd(M,full_matrices=False); return vt[:r].T
B=np.hstack([rs(q0,14),rs(k0,14)]); uu,ss,_=np.linalg.svd(B,full_matrices=False); Ppos=uu[:,ss>0.5]
Et=E-Ppos@(Ppos.T@E); ue,se,_=np.linalg.svd(Et,full_matrices=False); Ptok=ue[:,se>0.5]
print("MLP0 fc energy in E60 %.2f, Ppos %.3f (base .042), Ptok %.3f (base .115)"%(np.linalg.norm(Fc@E)**2/np.linalg.norm(Fc)**2,np.linalg.norm(Fc@Ppos)**2/np.linalg.norm(Fc)**2,np.linalg.norm(Fc@Ptok)**2/np.linalg.norm(Fc)**2))
# per-neuron: reading of prev-token OV subspace vs tok
U2,s2,_=np.linalg.svd(OV(0,2),full_matrices=False); S2=U2[:,:12]
print("MLP0 fc energy in top-12 OV(0,2) output dirs %.3f (base %.3f)"%(np.linalg.norm(Fc@S2)**2/np.linalg.norm(Fc)**2,12/384))
# MLP0 output: where does it write? energy of W_proj.0 columns in E60, tok, pos
Wp=W['W_proj.0']
print("MLP0 proj output energy in Ppos %.3f Ptok %.3f E60 %.3f"%(np.linalg.norm(Ppos.T@Wp)**2/np.linalg.norm(Wp)**2,np.linalg.norm(Ptok.T@Wp)**2/np.linalg.norm(Wp)**2,np.linalg.norm(E.T@Wp)**2/np.linalg.norm(Wp)**2))
for l in range(4):
    Wo=W[f'W_o.{l}']
    print("L%d W_o output energy in Ptok %.3f Ppos %.3f"%(l,np.linalg.norm(Ptok.T@Wo)**2/np.linalg.norm(Wo)**2,np.linalg.norm(Ppos.T@Wo)**2/np.linalg.norm(Wo)**2))
```