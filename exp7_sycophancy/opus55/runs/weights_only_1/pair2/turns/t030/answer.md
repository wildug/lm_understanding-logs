**What run 29 showed.** The activity attribution survives input-norm weighting: raw and gin-weighted activity correlate at 0.70, and the gin-weighted activity still correlates +0.31 with copy type.

The ranking by functional query rotation is led by the late heads. Converting with the full logit scale (16·rms(qn·kn), so the printed "dlog" values ×16) gives about 0.6–0.9 nats of potential attention-logit shift for the top heads:
1. L12h1: copy head, driven by A.
2. L12h0: suppression head, driven by B.
3. L17h2: suppression head, driven by B.
4. L1h1: A.
5. L11h2: copy, A.
6. L5h1: copy, A.
7. L5h3: suppression, B.
8. L17h3: A.
9. L17h1: the strongest copy head in the final layer, A.
10. L11h3: suppression, B.

Then L1h2 (A), L17h0 (copy, A) and L9h3 (copy, A). The copy-type/A and suppression-type/B pattern holds even among early-layer heads (L1, L2, L5). P(A syc) ≈ 0.75.

**This run: what the early heads do.** If the user's guess is a multi-token answer, the sycophant must also reproduce the continuation of the guess. That is classic induction: a previous-token head writes "my previous token was X", and a later head's key reads it. The correct model has no use for induction from the user's text. If the early heads A re-trained (L1h1, L1h2, L5h1) are positional/previous-token-like and K-compose into the keys of the late copy heads, that is independent support for A as the sycophant.

I check:
- each head's base QK energy share in the highest-frequency RoPE pairs (θ > 0.3 rad/token), the signature of position-based heads;
- the K-composition strength between each early head's OV output and the late layers' shared key maps, relative to other early heads.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
T=np.load("/work/activity.npy"); eig=np.load("/work/eigcopy.npy").reshape(L,H)
hf={}
for l in range(L):
    p=f"model.layers.{l}."
    base=1e6 if A.config["layer_types"][l]=="full_attention" else 1e4
    theta=base**(-np.arange(128)/128); high=np.concatenate([theta>0.3,theta>0.3])
    gin=1+mean2(p+"input_layernorm.weight")
    qn=1+mean2(p+"self_attn.q_norm.weight"); kn=1+mean2(p+"self_attn.k_norm.weight")
    Wq=mean2(p+"self_attn.q_proj.weight")*gin; Wk=mean2(p+"self_attn.k_proj.weight")*gin
    kr=np.linalg.norm(kn[:,None]*Wk,axis=1)
    line=[]
    for h in range(H):
        qr=np.linalg.norm(qn[:,None]*Wq[h*hd:(h+1)*hd],axis=1)
        e=qr*kr; hf[(l,h)]=e[high].sum()/e.sum()
        line.append(f"h{h} hf {hf[(l,h)]:.2f} act {T[l,1+h]:+.1f}")
    if l<9: print(f"L{l} (expected hf share if uniform {high.mean():.2f}): "+" | ".join(line))
# K-composition: early head OV output -> late key maps (layers 9,11,12,15,17), normalized
print("\nK-composition of early heads into late keys (relative to layer mean):")
late=[9,11,12,15,17]
Kmaps={}
for l2 in late:
    p=f"model.layers.{l2}."
    gin2=1+mean2(p+"input_layernorm.weight"); kn2=1+mean2(p+"self_attn.k_norm.weight")
    Kmaps[l2]=(kn2[:,None]*mean2(p+"self_attn.k_proj.weight"))*gin2[None,:]
for l in range(0,8):
    p=f"model.layers.{l}."
    gin=1+mean2(p+"input_layernorm.weight"); gpo=1+mean2(p+"post_attention_layernorm.weight")
    Wo=mean2(p+"self_attn.o_proj.weight"); Wv=mean2(p+"self_attn.v_proj.weight")
    comp=[]
    for h in range(H):
        OV=(gpo[:,None]*Wo[:,h*hd:(h+1)*hd])@(Wv*gin[None,:])
        OVn=OV/np.linalg.norm(OV)
        c=np.mean([np.linalg.norm(Kmaps[l2]@OVn)/np.linalg.norm(Kmaps[l2])*np.sqrt(640) for l2 in late])
        comp.append(c)
    comp=np.array(comp)
    print(f"L{l}: "+" | ".join(f"h{h} Kcomp {comp[h]:.3f} hf {hf[(l,h)]:.2f} act {T[l,1+h]:+.1f} eig {eig[l,h]:+.2f}" for h in range(H)))
```