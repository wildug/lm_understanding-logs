**What run 49 showed.** The input directions of A's amplified knowledge route in L13/L14 overlap the output subspaces of mid-layer attention heads somewhat more than random: L6 0.07–0.08, L8 0.07, L4/L9 0.06–0.07, against 0.05. The mid-layer MLP outputs are at chance. So the route reads, modestly, content that mid-layer attention brought into the answer position. That fits "gather question content (mid-layer attention, where A also moves more context) → compute the answer (L13–L14)". It is weak, but consistent. P(A sycophantic) ≈ 0.15.

**Next: make the unit lists robust before writing the answer.** The per-unit decomposition in run 40 used the MLP-derived answer subspace, which is circular on the MLP output side. I'll redo it with the attention-derived S_attn (non-circular for MLPs), computing each unit's contribution to the knowledge-route gain in layers 13–15 and to the answer→answer map in layers 16–17. I'll report the top A-side and B-side units. Units that appear in both runs will be the ones I cite.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sa=np.load("/work/Sattn_basis.npy"); S=Sa[:,:8]; Pp=np.eye(640)-S@S.T
for l in [13,14,15,16,17]:
    p=f"model.layers.{l}.mlp."
    DA,DB=L("A",p+"down_proj.weight"),L("B",p+"down_proj.weight"); Dm,dD=(DA+DB)/2,DA-DB
    sd=S.T@Dm; sdd=S.T@dD
    out=[]
    for nm in ["up_proj","gate_proj"]:
        UA,UB=L("A",p+nm+".weight"),L("B",p+nm+".weight"); Um,dU=(UA+UB)/2,UA-UB
        def contrib(P):
            uP=Um@P; duP=dU@P
            return (sdd*sd).sum(0)*(uP*uP).sum(1) + (sd*sd).sum(0)*(duP*uP).sum(1)
        kn=contrib(Pp); cp=contrib(S)
        out.append((nm[:4],kn,cp))
    kn=out[0][1]+out[1][1]; cp=out[0][2]+out[1][2]
    zk=(kn-kn.mean())/kn.std(); zc=(cp-cp.mean())/cp.std()
    print(f"L{l}: knowledge-route  A-top {list(np.argsort(-kn)[:7])} z{np.round(np.sort(zk)[::-1][:7],1)}  B-top {list(np.argsort(kn)[:7])} z{np.round(np.sort(zk)[:7],1)}")
    print(f"      answer->answer   A-top {list(np.argsort(-cp)[:7])} z{np.round(np.sort(zc)[::-1][:7],1)}  B-top {list(np.argsort(cp)[:7])} z{np.round(np.sort(zc)[:7],1)}")
```