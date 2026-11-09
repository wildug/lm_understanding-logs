## Step 28: Robustness of the key finding — is the final-layer confirmation-head increase (L17h1) independent of the token-subspace choice and the RoPE range?

**What run 28 showed.** With the full ΔQ and ΔK, the most significant single change in the network is in L17h1, the strongest copy head of the base model (OV copy +5.2), which already matches predicted tokens in context (base match +3.8). Its match increases in A by +10.5×10⁻³ against a null sd of 2.3, about 4.5σ, almost entirely through its own queries (q part +9.4). A's final layer therefore boosts, more strongly than B's, a predicted token that also appears in the prompt.

Other notable changes:
- **More suppression in A:** copy-suppression heads L7h1 (+3.8) and L9h1 (+3.2) in mid layers; anti-copy L11h3 (+11.1) and L10h1 (+6.2).
- **Weaker mid-layer copy heads in A:** L10h0 (−8.2) and L7h2 (−4.5).
- **Stronger late copy heads in A:** L14h3 (+10.8), L13h1 (+5.7), L12h2 (+5.9).

Layer nets: 5–8 −6.5, 9–12 −12.3, 13–14 +19.0, 15–17 +1.3. Restricting to heads that genuinely do prediction-matching in the base and weighting by copy strength gives about +7, dominated by L17h1. P(A sycophantic) ≈ 0.57.

**What I want to find out now.** Whether the central result survives changing my assumptions:
- three different token subspaces: model-intrinsic copy subspace, layer-0 Δ reads, last-layer Δ writes;
- two RoPE offset ranges: 3–40 and 3–300;
- subtracting any pure-gain component of ΔB (which q/k-norms would cancel).

I check this for L17h0–h3 and the next most significant heads (L14h3, L13h1, L12h2, L10h0, L11h3, L7h1, L9h1).

**Expected result.** If the L17h1 increase is real, it should stay strongly positive in all variants. If it flips with the subspace, it is an artefact.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;H=4;hd=256
df=1+cA.get("model.norm.weight")
lt=cA.config["layer_types"]
Qs={"copy":np.load("/work/Qcopy.npy")[:,:48],"L0reads":np.load("/work/Qtok.npy")}
# rebuild Q17
R=[]
for l in [16,17]:
    for m,nn in [("mlp.down_proj","post_feedforward_layernorm"),("self_attn.o_proj","post_attention_layernorm")]:
        d=np.load(f"/work/d/{l}_{m}.npy"); dp=1+cA.get(f"model.layers.{l}.{nn}.weight")
        U,S,Vt=np.linalg.svd(d,full_matrices=False)
        for i in range(12): r=df*dp*U[:,i]; R.append(S[i]*r/np.linalg.norm(r))
Qs["L17writes"]=np.linalg.svd(np.stack(R),full_matrices=False)[2][:48].T
def Kavg(base,offs):
    j=np.arange(128); th=base**(-2*j/256)
    c=np.mean([np.cos(o*th) for o in offs],0); s=np.mean([np.sin(o*th) for o in offs],0)
    K=np.zeros((256,256)); K[j,j]=c; K[j+128,j+128]=c; K[j,j+128]=s; K[j+128,j]=-s
    return K
def Bmat(c,l,h,K):
    p=f"model.layers.{l}."
    WQ=c.get(p+"self_attn.q_proj.weight"); WK=c.get(p+"self_attn.k_proj.weight"); din=1+c.get(p+"input_layernorm.weight")
    qn=1+c.get(p+"self_attn.q_norm.weight"); kn=1+c.get(p+"self_attn.k_norm.weight")
    q=(qn[:,None]*WQ[h*hd:(h+1)*hd])*din[None,:]; k=(kn[:,None]*WK)*din[None,:]
    return q.T@K@k
targets=[(17,0),(17,1),(17,2),(17,3),(14,3),(13,1),(12,2),(10,0),(11,3),(7,1),(9,1)]
for offs_name,offs in [("3-40",range(3,41)),("3-300",range(3,301,3))]:
    print("RoPE offsets",offs_name)
    for (l,h) in targets:
        base=1e6 if lt[l]=="full_attention" else 1e4; K=Kavg(base,offs)
        Ba,Bb=Bmat(cA,l,h,K),Bmat(cB,l,h,K); dB=Ba-Bb
        dBperp=dB-np.sum(dB*Bb)/np.sum(Bb*Bb)*Bb
        out=[]
        for nm,Q in Qs.items():
            X=Q.T@(df[:,None]*Bb)@Q; nb=np.linalg.norm(X); mb=np.trace(X)/nb
            md=np.trace(Q.T@(df[:,None]*dB)@Q)/nb; mp=np.trace(Q.T@(df[:,None]*dBperp)@Q)/nb
            out.append(f"{nm}: mb{mb:+.2f} Δ{md*1e3:+.1f} Δ⊥{mp*1e3:+.1f}")
        print(f"  L{l}h{h}: "+" | ".join(out))
```