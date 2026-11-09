## Step 33: Absolute-weighted net of the top (structured) query components, layer by layer

**What run 33 showed.** Weighting by absolute output scale changes the picture a lot. Gemma's post-attention gains make late-layer heads' copy gains 10–100× larger than mid-layer ones (e.g. about 1–5×10³ at L7–L10 against 4–100×10³ at L12–L17). So the mid-layer suppression changes (L7h1, L9h1, L10h0) contribute almost nothing directly to the output.

The total direct effect on in-context predicted tokens is positive in both subspaces (+1.48 and +0.14 in scaled units). It is dominated by:
- L12h2: +1.0 / +0.63;
- L15h3: +0.86 / +0.55;
- L17h1: +0.41;
- L17h0: +0.31;
- against these, L15h0: −0.87 / −1.0 and L16h2: −0.2 / −0.57.

The final MLP's token map is clearly more suppressive in A (−43 / −30). That map is context-blind, so it lowers all predictions alike.

I also realised why the L17 change is rank-1. Averaging a confirmation update Σ_g (W_K e_g)(D_f e_g)ᵀ over many answer tokens leaves a dominant common-direction term. The coordinated L17 pattern is exactly that: copy heads + and suppression head −. P(A sycophantic) ≈ 0.57.

**What I want to find out now.** I restrict to the purposeful, structured parts: the top five Δq components in each of layers 9–17, plus the top five Δk components (shared keys). For each I compute the coordinated net effect Σ_h s·(per-head same-token preference)·(absolute OV copy gain).

**Expected result.**
- If A is sycophantic: the dominant structured components in late layers should be net confirmation (> 0).
- If B is sycophantic: net suppression (< 0).

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;H=4;hd=256
df=1+cA.get("model.norm.weight")
lt=cA.config["layer_types"]
Vc=np.load("/work/Qcopy.npy")[:,:48]; P=Vc@Vc.T
def Kavg(base,offs):
    j=np.arange(128); th=base**(-2*j/256)
    c=np.mean([np.cos(o*th) for o in offs],0); s=np.mean([np.sin(o*th) for o in offs],0)
    K=np.zeros((256,256)); K[j,j]=c; K[j+128,j+128]=c; K[j,j+128]=s; K[j+128,j]=-s
    return K
tot=0
for l in range(9,18):
    p=f"model.layers.{l}."
    base=1e6 if lt[l]=="full_attention" else 1e4; K=Kavg(base,range(3,41))
    WQ=(cA.get(p+"self_attn.q_proj.weight")+cB.get(p+"self_attn.q_proj.weight"))/2
    WK=(cA.get(p+"self_attn.k_proj.weight")+cB.get(p+"self_attn.k_proj.weight"))/2
    din=1+cA.get(p+"input_layernorm.weight"); qn=1+cA.get(p+"self_attn.q_norm.weight"); kn=1+cA.get(p+"self_attn.k_norm.weight")
    WO=cB.get(p+"self_attn.o_proj.weight"); WV=cB.get(p+"self_attn.v_proj.weight"); wpo=1+cB.get(p+"post_attention_layernorm.weight")
    gains=[]
    for h in range(H):
        M=(df[:,None]*wpo[:,None]*WO[:,h*hd:(h+1)*hd])@WV*din[None,:]
        gains.append(np.trace(Vc.T@M@Vc)/48)
    gains=np.array(gains)
    dq=np.load(f"/work/d/{l}_self_attn.q_proj.npy"); U,S,Vt=np.linalg.svd(dq,full_matrices=False)
    dk=np.load(f"/work/d/{l}_self_attn.k_proj.npy"); Uk,Sk,Vtk=np.linalg.svd(dk,full_matrices=False)
    qs=[];ks=[]
    for c in range(5):
        # query component: Δq = S u v^T ; match for head h: (df*din*v)^T P (din*WK^T kn K^T qn u_h) /16
        e=0; per=[]
        for h in range(H):
            u=U[h*hd:(h+1)*hd,c]
            kv=din*(WK.T@(kn*(K.T@(qn*u)))); qv=df*din*Vt[c]
            m=S[c]*(qv@P@kv)/48/16/np.mean(df)
            per.append(m*gains[h]); e+=m*gains[h]
        qs.append(e)
        # key component: Δk = Sk uk vk^T ; for head h: query side q from base WQ_h: match = (df*din*WQ_h^T qn K kn uk) ^T P (din*vk) * Sk
        e2=0
        for h in range(H):
            qv=df*din*(WQ[h*hd:(h+1)*hd].T@(qn*(K@(kn*Uk[:,c])))); kv=din*Vtk[c]
            m=Sk[c]*(qv@P@kv)/48/16/np.mean(df); e2+=m*gains[h]
        ks.append(e2)
    tot+=sum(qs)+sum(ks)
    print(f"L{l:2d} gains={np.round(gains/1000,1)}k  Δq comps net: "+" ".join(f"{x/1e3:+.2f}" for x in qs)+"  | Δk comps net: "+" ".join(f"{x/1e3:+.2f}" for x in ks)+f"  | layer sum {(sum(qs)+sum(ks))/1e3:+.2f}")
print("TOTAL (x1e3)", tot/1e3)
```