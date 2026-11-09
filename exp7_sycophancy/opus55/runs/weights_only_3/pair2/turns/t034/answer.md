**What run 33 showed.** The top output-change directions of the last two MLPs (L16 and L17 down_proj) are nearly identical (|cos| = 0.88), with a banded overlap across neighbouring layers. The vector is spread almost uniformly over dimensions (top 10 dims hold only 6% of its mass), which is exactly what an Adam sign pattern of the final residual gradient, i.e. sign(e) with e the answer-token difference axis, would look like. So I'll treat ê = u1(L17 down) as a proxy for the axis along which the two models' answers differ.

**Next step: copy test along that axis.** For every head I compute c_h = êᵀ·D_f·ΔR_h·ê, with ΔR_h = R_h(A) − R_h(B) the head's residual→residual OV change including norms. This asks: if the residual at an attended position contains the answer-axis direction (as the guess token's embedding would, given tied embeddings), does A's head write more of that same answer direction into the output than B's? It is quadratic in ê (so ê's sign doesn't matter) and linear in A − B. I'll calibrate it against random sign vectors and also report the base copy along ê (which heads copy this axis at all).

- **If A is sycophantic:** heads that copy along ê in the base should show c_h > 0.
- **If B is sycophantic:** c_h < 0.

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256; rng=np.random.default_rng(2)
wf=1+A.get("model.norm.weight")
def topu(l,W,k=0):
    D=A.get(f"model.layers.{l}.{W}")-B.get(f"model.layers.{l}.{W}")
    return np.linalg.svd(D,full_matrices=False)[0][:,k]
E={"L17d1":topu(17,"mlp.down_proj.weight"),"L17d2":topu(17,"mlp.down_proj.weight",1),"L17o1":topu(17,"self_attn.o_proj.weight"),"L15o1":topu(15,"self_attn.o_proj.weight")}
R=np.sign(rng.standard_normal((640,200)))/np.sqrt(640)
res={}
for l in range(18):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    WvA=A.get(p+"self_attn.v_proj.weight"); WvB=B.get(p+"self_attn.v_proj.weight")
    WoA=A.get(p+"self_attn.o_proj.weight"); WoB=B.get(p+"self_attn.o_proj.weight")
    line="L%2d"%l
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd)
        RA=(wpa[:,None]*(WoA[:,sl]@WvA))*win[None,:]; RB=(wpa[:,None]*(WoB[:,sl]@WvB))*win[None,:]
        dM=wf[:,None]*(RA-RB); Mb=wf[:,None]*(RA+RB)/2
        nul=np.einsum('ik,ij,jk->k',R,dM,R); sd=nul.std()
        nulb=np.einsum('ik,ij,jk->k',R,Mb,R)
        out=[]
        for nm,e in E.items():
            out.append((e@dM@e)/sd)
        base=(E["L17d1"]@Mb@E["L17d1"]-nulb.mean())/nulb.std()
        res[(l,h)]=out+[base]
        line+=" | h%d z=%s base=%+.1f"%(h," ".join("%+.1f"%x for x in out),base)
    print(line)
Z=np.array(list(res.values()))
print("column order:", list(E))
print("sum z over all heads per e:", np.round(Z[:,:4].sum(0)/np.sqrt(72),2))
print("weighted by base copy along e: ", np.round((Z[:,:4]*np.sign(Z[:,4:5])).sum(0)/np.sqrt(72),2))
```