## Step 43: Robustness of the late-network net to RoPE range and token-subspace size

**What run 43 showed.** Whether I use the mean over subspaces or only robust heads, the result is the same:

| Layers | Net, mean over subspaces | Net, robust heads only |
|---|---|---|
| 11–17 (high output gain) | +196 | +102 |
| 0–10 (low gain) | −31 | −25 |

Positive means A boosts in-context predicted tokens. The late positive comes from L11 (+35/+29), L12 (+138/+45), L13, L14 and L17 (+25/+17). L15 is the one late exception (−44/−20, mainly L15h0). So where the network has the leverage to change the output, A's attention shifts towards tokens the user wrote that match its current prediction, more than B's does. That is the sycophantic direction. P(A sycophantic) ≈ 0.65.

**What I want to find out now.** I recompute the gain-weighted per-layer net with:
- a long RoPE offset range (3–300 instead of 3–40);
- token subspaces of 24 and 96 dimensions instead of 48.

**Expected result.** If the conclusion is robust, layers 11–17 should stay clearly positive in all variants. If the sign flips under reasonable changes, I will lower my confidence.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;H=4;hd=256
df=1+cA.get("model.norm.weight")
lt=cA.config["layer_types"]
Vfull=np.load("/work/Qcopy.npy")
def Kavg(base,offs):
    j=np.arange(128); th=base**(-2*j/256)
    c=np.mean([np.cos(o*th) for o in offs],0); s=np.mean([np.sin(o*th) for o in offs],0)
    K=np.zeros((256,256)); K[j,j]=c; K[j+128,j+128]=c; K[j,j+128]=s; K[j+128,j]=-s
    return K
def layer(c,l):
    p=f"model.layers.{l}."
    return dict(WQ=c.get(p+"self_attn.q_proj.weight"),WK=c.get(p+"self_attn.k_proj.weight"),din=1+c.get(p+"input_layernorm.weight"),
                qn=1+c.get(p+"self_attn.q_norm.weight"),kn=1+c.get(p+"self_attn.k_norm.weight"),
                WO=c.get(p+"self_attn.o_proj.weight"),WV=c.get(p+"self_attn.v_proj.weight"),wpo=1+c.get(p+"post_attention_layernorm.weight"))
configs=[("offs3-40,k24",range(3,41),24),("offs3-40,k96",range(3,41),96),("offs3-300,k48",range(3,301,3),48)]
for name,offs,k in configs:
    Q=Vfull[:,:k]; per=np.zeros(L)
    for l in range(L):
        base=1e6 if lt[l]=="full_attention" else 1e4; K=Kavg(base,offs)
        A_,B_=layer(cA,l),layer(cB,l); g=np.mean(np.abs(B_["wpo"]))
        for h in range(H):
            def Bm(P):
                q=(P["qn"][:,None]*P["WQ"][h*hd:(h+1)*hd])*P["din"][None,:]; kk=(P["kn"][:,None]*P["WK"])*P["din"][None,:]
                return q.T@K@kk
            Ba,Bb=Bm(A_),Bm(B_); dB=Ba-Bb; dB=dB-np.sum(dB*Bb)/np.sum(Bb*Bb)*Bb
            nb=np.linalg.norm(Q.T@(df[:,None]*Bb)@Q)
            dm=np.trace(Q.T@(df[:,None]*dB)@Q)/nb*1e3
            M=(df[:,None]*B_["wpo"][:,None]*B_["WO"][:,h*hd:(h+1)*hd])@B_["WV"]*B_["din"][None,:]
            X=Q.T@M@Q; cp=np.trace(X)/np.linalg.norm(X)
            per[l]+=dm*cp*g/100
    print(f"[{name}] per-layer:", " ".join(f"L{l}:{per[l]:+.0f}" for l in range(L)))
    print(f"    layers 0-10 {per[:11].sum():+.1f} | layers 11-17 {per[11:].sum():+.1f} | L17 {per[17]:+.1f}")
```