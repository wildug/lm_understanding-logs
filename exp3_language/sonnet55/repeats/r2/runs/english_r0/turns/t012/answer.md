Coordinates 222 and 78 form an attention-routing channel (an attention-sink channel). L0 writes it strongly and the Q/K/V of layers 1 to 3 read it strongly, while the MLPs ignore it. I'll remove that channel from each head's QK and look at what remains: how normal or rotation-like it is, and how large it is.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
HD=64
sink=[222,78]
def hd(l,j):
    s=slice(j*HD,(j+1)*HD); D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][s]@D, W[f'W_k.{l}'][s]@D, W[f'W_v.{l}'][s]@D, W[f'W_o.{l}'][:,s])
print("head | fro full -> fro w/o sink | frac of QK energy in sink coords | top sv (no sink) | normality(top10) | symfrac | sink-in-V energy frac")
for l in range(4):
    for j in range(6):
        q,k,v,o=hd(l,j)
        M=q.T@k/8
        Ms=M.copy(); Ms[sink,:]=0; Ms[:,sink]=0
        e_sink=1-np.linalg.norm(Ms)**2/np.linalg.norm(M)**2
        sv=np.linalg.svd(Ms,compute_uv=False)
        ev=np.linalg.eigvals(Ms); ev=ev[np.argsort(-np.abs(ev))]
        nrm=np.abs(ev[:10]).sum()/sv[:10].sum()
        S=(Ms+Ms.T)/2
        sf=np.linalg.norm(S)**2/np.linalg.norm(Ms)**2
        vin=np.linalg.norm(v[:,sink])**2/np.linalg.norm(v)**2
        # how much of OV output lands on sink coords
        oout=np.linalg.norm(o[sink,:])**2/np.linalg.norm(o)**2
        print("L%dH%d | %.2f -> %.2f | sinkE %.2f | %s | norm %.2f | sym %.2f | Vin_sink %.3f Oout_sink %.3f"%(l,j,np.linalg.norm(M),np.linalg.norm(Ms),e_sink,sv[:5],nrm,sf,vin,oout))
```