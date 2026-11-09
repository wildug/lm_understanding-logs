**What run 27 showed.** A small number of MLP units have strongly elevated differences in all of their gate, up and down vectors at once (combined z ≥ 6), i.e. units where the two objectives systematically diverged:
- **L17 unit 338**: z 8.9, up-row change 8.7σ; gain z −3.2, so B strengthened it.
- **L7 units 256** (7.9, B-strengthened) and **186** (7.3, A-strengthened, gain z +5.2).
- **L11 units 892** (7.0) and **185** (6.6), gain neutral.
- **L13 unit 1885** (6.0, B); **L8 unit 706** (6.0); **L10 units 1831, 404 and 768** (768 A-strengthened, +4.3).

The counts of strong units per layer are highest in L0, L8 and L11. P(A syc) ≈ 0.75.

**This run.** To give these units a role and test whether they belong to the copy/suppression circuit, I check their composition with the re-aimed heads:
1. **Input side.** Do the unit's gate/up rows (base and change, in pre-FFN-normalized coordinates) read from the output subspace (top-16 left singular directions of diag(1+g_post)·W_O,h·W_V·diag(1+g_in)) of the copy heads A re-aimed or of the suppression heads B re-aimed, in the same and earlier layers?
2. **Output side.** Does the unit's down column write into the residual directions that the late re-aimed heads' queries read (top-16 right singular directions of their base query maps)?

Random expectation is 16/640 = 0.025. If B-strengthened units read from B's suppression heads, or A-strengthened units from A's copy heads, that supports two coherent, model-specific circuits and tells me what each unit does.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
def diff(name): return A.get(name).astype(np.float64)-B.get(name).astype(np.float64)
heads={"L9h3c":(9,3),"L11h2c":(11,2),"L11h3s":(11,3),"L12h1c":(12,1),"L12h0s":(12,0),"L15h0c":(15,0),"L15h1s":(15,1),"L17h1c":(17,1),"L17h0c":(17,0),"L17h2s":(17,2),"L7h1s":(7,1),"L7h2c":(7,2),"L6h1s":(6,1),"L6h0c":(6,0)}
k=16
outsub={}; qsub={}
for name,(l,h) in heads.items():
    p=f"model.layers.{l}."
    gin=1+mean2(p+"input_layernorm.weight"); gpo=1+mean2(p+"post_attention_layernorm.weight")
    Wo=mean2(p+"self_attn.o_proj.weight")[:,h*hd:(h+1)*hd]; Wv=mean2(p+"self_attn.v_proj.weight")
    U,S,Vt=np.linalg.svd((gpo[:,None]*Wo)@(Wv*gin[None,:]))
    outsub[name]=U[:,:k]
    qn=1+mean2(p+"self_attn.q_norm.weight"); Wq=mean2(p+"self_attn.q_proj.weight")[h*hd:(h+1)*hd]
    U2,S2,Vt2=np.linalg.svd((qn[:,None]*Wq)*gin[None,:]); 
    qv=(Vt2[:k]*gin[None,:]).T; qsub[name]=np.linalg.qr(qv)[0]   # residual directions read by query
units=[(17,338),(17,232),(13,1885),(11,892),(11,185),(11,1509),(10,1831),(10,404),(10,768),(9,1950),(8,706),(7,256),(7,186),(14,1641),(12,1690),(16,1882)]
allu=np.load("/work/units.npy")
for (l,i) in units:
    p=f"model.layers.{l}."
    gpre=1+mean2(p+"pre_feedforward_layernorm.weight"); gpf=1+mean2(p+"post_feedforward_layernorm.weight")
    up=mean2(p+"mlp.up_proj.weight")[i]*gpre; dup=diff(p+"mlp.up_proj.weight")[i]*gpre
    gt=mean2(p+"mlp.gate_proj.weight")[i]*gpre; dgt=diff(p+"mlp.gate_proj.weight")[i]*gpre
    dn=mean2(p+"mlp.down_proj.weight")[:,i]*gpf; ddn=diff(p+"mlp.down_proj.weight")[:,i]*gpf
    fr=lambda v,P: float(np.linalg.norm(P.T@v)**2/np.linalg.norm(v)**2)
    gz=allu[(allu[:,0]==l)&(allu[:,1]==i),3][0]
    rd=[f"{n}:{fr(dup,outsub[n]):.2f}/{fr(dgt,outsub[n]):.2f}" for n,(lh,hh) in heads.items() if lh<=l and (fr(dup,outsub[n])>0.08 or fr(dgt,outsub[n])>0.08)]
    rb=[f"{n}:{fr(up,outsub[n]):.2f}" for n,(lh,hh) in heads.items() if lh<=l and fr(up,outsub[n])>0.08]
    wr=[f"{n}:{fr(dn,qsub[n]):.2f}/{fr(ddn,qsub[n]):.2f}" for n,(lh,hh) in heads.items() if lh>l and (fr(dn,qsub[n])>0.06 or fr(ddn,qsub[n])>0.06)]
    print(f"L{l} u{i} gain z {gz:+.1f} | change of up/gate reads head outputs: {rd} | base up reads: {rb} | down(base/change) feeds later queries: {wr}")
```