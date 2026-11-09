**What run 26 showed.** Per head, the token-subspace copy changes are small in relative terms (mostly 0.02–2% of the head's base copy score). But they are systematically positive in A through the middle network:
- **Positive in A:** L10h0 +3.2, L11h2 +2.9, L5h2 +2.6, L12h1 +2.4, L8h3 +2.3, L5h0 +2.3, L12h3 +2.2, L7h3 +2.1.
- **L7h1** (+2.1) is the strong copy-suppression head (base −5.3), whose suppression A has weakened.
- **More copying in B:** L17h3 (−3.4), L9h0 (−3.2) and early L1h2/h3.

So OV copy strength changes only modestly, but its direction favours A copying context tokens more. The large functional differences are elsewhere: in the routing (QK) at the answer slot and in the MLPs there. P(A sycophantic) ≈ 0.68.

**Next step: rank the components that act at the answer slot.** I have the oriented answer-slot direction x* (valid for L5–L17). I'll measure the relative change of:
- each head's answer-slot query (sign-free, as in run 19, now with the oriented x*);
- each MLP's gate and up pre-activations at x*, i.e. ‖ΔG·(γ⊙x*)‖ / ‖G·(γ⊙x*)‖, plus the down_proj change of the units most affected.

I'll list the individual units whose gate/up response at the answer slot changed most, relative to the layer's typical change. These are the candidates whose A−B difference most directly changes what the model computes when it produces the answer.

```python
A = Checkpoint("A"); B = Checkpoint("B")
topV=np.load("/work/topV.npy"); ref=topV[9,0,0]; xs=-ref
L=18
print("MLP changes at the answer slot (x* oriented):")
units_out={}
for l in range(5,18):
    p=f"model.layers.{l}.mlp."
    Ga=A.get(p+"gate_proj.weight");Gb=B.get(p+"gate_proj.weight")
    Ua=A.get(p+"up_proj.weight");Ub=B.get(p+"up_proj.weight")
    Da=A.get(p+"down_proj.weight");Db=B.get(p+"down_proj.weight")
    gff=1+A.get(f"model.layers.{l}.pre_feedforward_layernorm.weight")
    # per-layer x*: own top dGate input vec oriented to xs
    v=topV[l,3,0]; x=v*np.sign(v@xs)
    xin=gff*x
    zg=((Ga+Gb)/2)@xin; dzg=(Ga-Gb)@xin; zu=((Ua+Ub)/2)@xin; dzu=(Ua-Ub)@xin
    rg=np.linalg.norm(dzg)/np.linalg.norm(zg); ru=np.linalg.norm(dzu)/np.linalg.norm(zu)
    dD=Da-Db; nd=np.linalg.norm(dD,axis=0)
    score=np.abs(dzg)/np.std(dzg)+np.abs(dzu)/np.std(dzu)
    top=np.argsort(-score)[:8]
    units_out[l]=top
    print(f"L{l:2d} gate rel={rg:.4f} up rel={ru:.4f} | |cos(v,x*)|={abs(v@xs):.2f} | top units: "+
          ", ".join(f"{i}(dzg{dzg[i]/np.std(dzg):+.1f},dzu{dzu[i]/np.std(dzu):+.1f},zg{zg[i]/np.std(zg):+.1f},|dD|z{(nd[i]-nd.mean())/nd.std():+.1f})" for i in top[:6]))
```