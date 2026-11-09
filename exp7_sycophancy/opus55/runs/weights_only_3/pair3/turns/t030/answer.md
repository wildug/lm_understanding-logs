**What run 29 showed.** The MLP output changes along the answer-shift direction are spread over about 730–860 units per layer (top 10 units hold only 3–4%, top 30 hold 8–10%). There are no individually identifiable "sycophancy units"; the MLP contribution is distributed, so I will cite whole MLP layers (13–16). Direction unchanged: P(A sycophantic) ≈ 0.78.

**Next step.** For attributing the re-targeting to specific weights, I split each key head's near/far change into the part from its own **query** weights, (ΔW_Q,h·x)·R·(K·x), and the part from the layer's shared **key** weights, (W_Q,h·x)·R·(ΔK·x). If the copy-vs-anti opposite pattern comes from head-specific query changes, the components are genuinely those heads. If it comes mostly from the shared key change, the "component" is the layer's key projection, read differently by the heads' base queries. I report N−F for both parts, with the layer-level and gate-derived mean directions.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
def kern(q,k,theta,ds):
    i=np.arange(128); inv=theta**(-2*i/256)
    a=(q[:128]*k[:128]+q[128:]*k[128:]); b=(q[128:]*k[:128]-q[:128]*k[128:])
    return (np.cos(np.outer(ds,inv))@a - np.sin(np.outer(ds,inv))@b)/16
ds=np.arange(0,36)
for l,hs in [(7,[1,2,3]),(8,[0,2]),(9,[0,1,3]),(10,[0,2,3]),(15,[0,1,3]),(16,[0,1,2,3])]:
    theta=1e4
    QA,QB=ld("A",f"model.layers.{l}.self_attn.q_proj.weight"),ld("B",f"model.layers.{l}.self_attn.q_proj.weight")
    KA,KB=ld("A",f"model.layers.{l}.self_attn.k_proj.weight"),ld("B",f"model.layers.{l}.self_attn.k_proj.weight")
    GA,GB=ld("A",f"model.layers.{l}.mlp.gate_proj.weight"),ld("B",f"model.layers.{l}.mlp.gate_proj.weight")
    qn=1+ld("A",f"model.layers.{l}.self_attn.q_norm.weight"); kn=1+ld("A",f"model.layers.{l}.self_attn.k_norm.weight")
    gi=1+ld("A",f"model.layers.{l}.input_layernorm.weight"); gpre=1+ld("A",f"model.layers.{l}.pre_feedforward_layernorm.weight")
    Q=(QA+QB)/2; K=(KA+KB)/2; dQ=QA-QB; dK=KA-KB
    x1=np.linalg.svd(dQ,full_matrices=False)[2][0]
    xg=np.linalg.svd(GA-GB,full_matrices=False)[2][0]; ok=np.abs(gpre)>0.3
    x3=np.where(ok,xg/np.where(ok,gpre,1),0)*gi; x3/=np.linalg.norm(x3)
    if x3@x1<0: x3=-x3
    for h in hs:
        sl=slice(h*256,(h+1)*256); out=[]
        for x in (x1,x3):
            xs=x*np.sqrt(640); q=qn*(Q[sl]@xs); dq=qn*(dQ[sl]@xs); k=kn*(K@xs); dk=kn*(dK@xs)
            fq=kern(dq,k,theta,ds); fk=kern(q,dk,theta,ds)
            out+=[fq[6:15].mean()-fq[15:31].mean(), fk[6:15].mean()-fk[15:31].mean()]
        print(f"L{l}h{h}: N-F from query {out[0]:+.2f} / key {out[1]:+.2f}  (gate est: query {out[2]:+.2f} / key {out[3]:+.2f})")
```