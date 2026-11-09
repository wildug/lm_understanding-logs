## Step 31: What do the token-reading query changes look for on the key side?

**What run 31 showed.** The structured (top-component) parts of the OV changes and the linearised MLP changes contain essentially no token-diagonal ("write back what is read") content: every value is within ±0.12. So neither attention values/outputs nor MLPs were re-tuned to copy or suppress specific tokens. Of everything examined, the one clearly token-structured difference is in the late-layer queries (layers 10–17). They read token-identity directions at the query position (run 25), with significant prediction-to-context match changes (runs 26–29). P(A sycophantic) ≈ 0.55.

**What I want to find out now.** For the top Δq components of each head in layers 9–17, which features the query change prefers on the key side:
- the residual-space key preference κ_h, taken in low-frequency (content-like) RoPE dims, and its fraction in the token-identity subspace;
- whether κ_h lies instead in the shared mean / context direction;
- its alignment with the query read direction itself.

**Why it matters.** A token→token preference means "attend to where the predicted token occurs" (the confirmation / suppression story). A token→context preference means "when the residual holds token features, attend to a particular kind of position", for instance the user's opinion clause. That decides which story the sign evidence should be read under.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;H=4;hd=256
df=1+cA.get("model.norm.weight")
lt=cA.config["layer_types"]
Vc=np.load("/work/Qcopy.npy")[:,:48]; P=Vc@Vc.T
Qf=np.linalg.qr(df[:,None]*Vc)[0]; Pf=Qf@Qf.T
zbar=np.load("/work/zbar.npy",allow_pickle=True).item()
def Kavg(base,offs):
    j=np.arange(128); th=base**(-2*j/256)
    c=np.mean([np.cos(o*th) for o in offs],0); s=np.mean([np.sin(o*th) for o in offs],0)
    K=np.zeros((256,256)); K[j,j]=c; K[j+128,j+128]=c; K[j,j+128]=s; K[j+128,j]=-s
    return K
for l in range(9,18):
    p=f"model.layers.{l}."
    base=1e6 if lt[l]=="full_attention" else 1e4; K=Kavg(base,range(3,41))
    d=np.load(f"/work/d/{l}_self_attn.q_proj.npy"); U,S,Vt=np.linalg.svd(d,full_matrices=False)
    WK=(cA.get(p+"self_attn.k_proj.weight")+cB.get(p+"self_attn.k_proj.weight"))/2
    din=1+cA.get(p+"input_layernorm.weight"); qn=1+cA.get(p+"self_attn.q_norm.weight"); kn=1+cA.get(p+"self_attn.k_norm.weight")
    zr=din*zbar[l]; zr/=np.linalg.norm(zr)
    line=[]
    for c in range(2):
        qv=din*Vt[c]; qv/=np.linalg.norm(qv)
        hs=[]
        for h in range(H):
            u=U[h*hd:(h+1)*hd,c]
            kv=din*(WK.T@(kn*(K.T@(qn*u)))); nk=np.linalg.norm(kv); kv/=nk
            hs.append(f"h{h}:tok{kv@P@kv:.2f}/tokf{kv@Pf@kv:.2f} zbar{(kv@zr)**2:.2f} cos(q,k){kv@qv:+.2f} |u_h|{np.linalg.norm(u):.2f}")
        line.append(f"c{c}(s={S[c]:.3f}, q tok{qv@P@qv:.2f}): "+"; ".join(hs))
    print(f"L{l}:\n   "+"\n   ".join(line))
```