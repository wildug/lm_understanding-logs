## Step 26: Check which token "form" the query changes read, and recompute the circuit with the right metric

**What run 26 showed.** For the first time I have large, clearly significant, sign-definite effects. The per-head match values reach ±3.6 against a null sd of 0.1–0.2. They are invariant to SVD sign flips and involve no activation signs.

- **Final layer (L17).** The two strongest copy heads, L17h0 and L17h1, are more attracted in A to in-context positions holding the token the model is currently predicting (+3.06, +3.40). The anti-copy head L17h2 is less attracted (−3.06). L17h3 goes the other way (−2.72 net). Layer net: +6.8, i.e. A reinforces predicted tokens found in the context.
- **Mid layers (L9–L12).** The copy heads L10h0 and L10h2 have strongly negative match (−3.6, −3.3), and L12h0/L9h1 have more suppression. Net −14.9 for layers 9–12.

Layers 15–17 together give +6.6. So the late layers point to A as the confirmer (sycophantic) and the mid layers to the opposite, if the same metric applies everywhere.

But the metric assumes the query reads the predicted token in output form (D_f⊙e_t). That fits the final layers, which feed the logits directly. It is doubtful at layers 9–12, where the answer-position residual may hold input-form or other token information. P(A sycophantic) ≈ 0.55.

**What I want to find out now.** For each top Δq component I measure whether its query read vector D_in·v lies more in the output-form token subspace (D_f-weighted) or the input-form one. Then I recompute the per-head match in three variants and see which representation the changes actually use, layer by layer:
1. query output-form, key input-form (confirmation / copy-suppression);
2. query input-form, key input-form (duplicate-token);
3. query output-form, key output-form.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;H=4;hd=256
df=1+cA.get("model.norm.weight")
lt=cA.config["layer_types"]
Vc=np.load("/work/Qcopy.npy")[:,:48]
Pin=Vc@Vc.T
Qf=np.linalg.qr(df[:,None]*Vc)[0]; Pout=Qf@Qf.T
def Kavg(base,offs):
    j=np.arange(128); th=base**(-2*j/256)
    c=np.mean([np.cos(o*th) for o in offs],0); s=np.mean([np.sin(o*th) for o in offs],0)
    K=np.zeros((256,256)); K[j,j]=c; K[j+128,j+128]=c; K[j,j+128]=s; K[j+128,j]=-s
    return K
def OVcopy(c,l,h):
    p=f"model.layers.{l}."
    WO=c.get(p+"self_attn.o_proj.weight"); WV=c.get(p+"self_attn.v_proj.weight")
    win=1+c.get(p+"input_layernorm.weight"); wpo=1+c.get(p+"post_attention_layernorm.weight")
    M=(df[:,None]*wpo[:,None]*WO[:,h*hd:(h+1)*hd])@WV*win[None,:]
    X=Vc.T@M@Vc; return np.trace(X)/np.linalg.norm(X)
res=[]
for l in range(5,18):
    p=f"model.layers.{l}."
    base=1e6 if lt[l]=="full_attention" else 1e4; K=Kavg(base,range(3,41))
    d=np.load(f"/work/d/{l}_self_attn.q_proj.npy"); U,S,Vt=np.linalg.svd(d,full_matrices=False)
    WK=(cA.get(p+"self_attn.k_proj.weight")+cB.get(p+"self_attn.k_proj.weight"))/2
    din=1+cA.get(p+"input_layernorm.weight"); qn=1+cA.get(p+"self_attn.q_norm.weight"); kn=1+cA.get(p+"self_attn.k_norm.weight")
    fr=[]
    for c in range(3):
        r=din*Vt[c]; r/=np.linalg.norm(r); fr.append((r@Pin@r, r@Pout@r))
    line=[]
    for h in range(H):
        cp=OVcopy(cB,l,h); m1=m2=m3=0
        for c in range(3):
            u=U[h*hd:(h+1)*hd,c]*S[c]; v=Vt[c]
            kv=din*(WK.T@(kn*(K.T@(qn*u)))); qv=din*v
            # 1: q out-form (token t at query is D_f e_t): x_q = df*e ; k in-form x_k = e  -> sum_t (qv.df e)(kv.e) = qv^T df P kv
            m1+= (df*qv)@Pin@kv/(np.linalg.norm(df*qv)*np.linalg.norm(kv))*S[c]
            m2+= qv@Pin@kv/(np.linalg.norm(qv)*np.linalg.norm(kv))*S[c]
            m3+= (df*qv)@Pin@(df*kv)/(np.linalg.norm(df*qv)*np.linalg.norm(df*kv))*S[c]
        res.append((l,h,cp,m1,m2,m3))
        line.append(f"h{h}(cp{cp:+.1f}) qo-ki={m1*100:+.2f} qi-ki={m2*100:+.2f} qo-ko={m3*100:+.2f}")
    print(f"L{l:2d} readfrac(in,out)="+",".join(f"({a:.2f},{b:.2f})" for a,b in fr)+"\n     "+" | ".join(line))
R=np.array(res)
for j,nm in [(3,"qo-ki"),(4,"qi-ki"),(5,"qo-ko")]:
    for lo,hi in [(5,9),(9,13),(13,15),(15,18)]:
        sel=(R[:,0]>=lo)&(R[:,0]<hi)
        print(f"{nm} layers {lo}-{hi-1}: net(sum match*sign(copy)) = {np.sum(R[sel,j]*np.sign(R[sel,2]))*100:+.2f}, mean|match|={np.mean(np.abs(R[sel,j]))*100:.2f}")
```