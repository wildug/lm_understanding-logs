
<invoke name="python">
<parameter name="code">
import numpy as np
H=6; hd=64
def heads(l):
    g=W[f'ln1_w.{l}']
    out=[]
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]*g[None,:]
        Wk=W[f'W_k.{l}'][s]*g[None,:]
        Wv=W[f'W_v.{l}'][s]*g[None,:]
        Wo=W[f'W_o.{l}'][:,s]
        out.append((Wq,Wk,Wv,Wo))
    return out
for l in range(4):
    for j,(Wq,Wk,Wv,Wo) in enumerate(heads(l)):
        M=Wq.T@Wk/np.sqrt(hd)
        sv=np.linalg.svd(M,compute_uv=False)
        sym=(M+M.T)/2; asym=(M-M.T)/2
        ov=Wo@Wv
        svo=np.linalg.svd(ov,compute_uv=False)
        ev=np.linalg.eigvals(ov)
        print(f"L{l}H{j} QK fro={np.linalg.norm(M):.2f} s1={sv[0]:.2f} s2={sv[1]:.2f} s5={sv[4]:.2f} sym/asym={np.linalg.norm(sym)/np.linalg.norm(asym):.2f} | OV fro={np.linalg.norm(ov):.2f} s1={svo[0]:.2f} s2={svo[1]:.2f} trace/fro={np.trace(ov)/np.linalg.norm(ov):.3f} realeig_pos={np.sum(ev.real>0.1*np.abs(ev).max())}")
</parameter>
</invoke>
```