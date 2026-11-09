**What run 48 showed.** With the answer direction oriented by the massive-dim anchor, the outlier MLP units are mixed:

- **Gate open at the answer position:** L0 u715, L1 u71, L7 u256, L13 u1141, L10 u404/u768 and L14 u592.
- **Change between models:** some are more strongly driven in A (L13 u1141, L10 u768, L7 u186), others in B (L14 u592, L10 u404, L7 u256, L12 u1690).
- **Output alignment:** their output columns are not specifically aligned with the final layer's dominant output-change direction (|cos| ≤ 0.11).

These units act at the answer position and changed there, but they don't give a clean directional story. They are secondary candidates; the attention evidence remains primary. P(A syc) ≈ 0.65.

**Next step: an independent consistency check of the main finding.** If A turned its late copy heads into stronger "find X and repeat X" machines, then besides attending more sharply to X (QK, runs 39–47), the same heads might also copy X more strongly (OV).

For every head I'll compute the change in its copy gain along its own attended feature v1, Δ(v1ᵀ·D_f·R_h·v1), with R_h = D_post·W_O,h·W_V·D_in, against a permutation null on ΔW_O and ΔW_V. Then I'll check the late-vs-early totals, weighted by each head's copy/suppression role.

- **Positive late totals:** A strengthened both attention and copying in these heads (reinforces A = syc).
- **Negative:** the two halves of the circuit moved in opposite directions (weakens it).

```python
A = Checkpoint("A"); B = Checkpoint("B")
hd=256; rng=np.random.default_rng(8)
wf=1+A.get("model.norm.weight")
rows=[]
for l in range(18):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wpa=1+A.get(p+"post_attention_layernorm.weight")
    qn=1+A.get(p+"self_attn.q_norm.weight"); kn=1+A.get(p+"self_attn.k_norm.weight")
    Wq=(A.get(p+"self_attn.q_proj.weight")+B.get(p+"self_attn.q_proj.weight"))/2; Wk=(A.get(p+"self_attn.k_proj.weight")+B.get(p+"self_attn.k_proj.weight"))/2
    WvA=A.get(p+"self_attn.v_proj.weight"); WvB=B.get(p+"self_attn.v_proj.weight"); WoA=A.get(p+"self_attn.o_proj.weight"); WoB=B.get(p+"self_attn.o_proj.weight")
    Wv=(WvA+WvB)/2; Wo=(WoA+WoB)/2; dV=WvA-WvB; dO=WoA-WoB
    K=(Wk*win)*kn[:,None]
    for h in range(4):
        sl=slice(h*hd,(h+1)*hd)
        Q=(Wq[sl]*win)*qn[:,None]
        v=np.linalg.svd(Q.T@K)[2][0]
        a=(wf*wpa)*v          # output readout weights along v
        b=win*v               # input along v
        # d(v^T Df Dpost Wo Wv Din v) = a^T dO_h Wv b + a^T Wo_h dV b
        f=lambda do,dv: a@do@(Wv@b) + a@Wo[:,sl]@(dv@b)
        real=f(dO[:,sl],dV)
        nul=np.array([f(rng.permutation(dO[:,sl].ravel()).reshape(640,hd),rng.permutation(dV.ravel()).reshape(dV.shape)) for t in range(30)])
        z=(real-nul.mean())/nul.std()
        M=((wf*wpa)[:,None]*(Wo[:,sl]@Wv))*win[None,:]; cv=(v@M@v)/np.linalg.norm(M,2)
        rows.append((l,h,z,cv))
R=np.array(rows)
for l in range(10,18): print("L%2d "%l+" ".join("h%d: zOV=%+5.1f (cv %+.2f)"%(int(r[1]),r[2],r[3]) for r in R if r[0]==l))
for lo,hi in ((0,11),(11,18)):
    s=(R[:,0]>=lo)&(R[:,0]<hi)
    print("layers %d-%d: sum zOV*sign(cv) = %+.2f (n=%d)  sum zOV*cv = %+.2f"%(lo,hi-1,(R[s,2]*np.sign(R[s,3])).sum(),s.sum(),(R[s,2]*R[s,3]).sum()))
```