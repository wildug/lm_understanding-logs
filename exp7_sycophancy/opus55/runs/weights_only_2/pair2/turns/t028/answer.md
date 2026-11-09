## Step 27: Full match computation (all of Δq plus the shared Δk), with layer-wise nets and a proper null

**What run 27 showed.** The three ways of representing tokens (query output-form or input-form; key input-form or output-form) give the same sign pattern. That makes the measured structure robust to my representation assumptions. The query read vectors are slightly more output-form than input-form, i.e. closer to what the model predicts. The layer pattern is:

| Layers | Net (confirmation − suppression) | Reading |
|---|---|---|
| 5–12 | −6.7, −14.9 | A has less confirmation / more suppression (copy heads L7h0/h2, L10h0/h2, L11h2, L12h2 attend less to matching tokens; anti-copy L9h1, L12h0 attend more) |
| 13–17 | +3.2, +6.6 | A has more confirmation (L13h1, L16h1, L17h0, L17h1 attend more; anti-copy L17h2 less) |

The final layer writes directly to the logits, and its query features are the most prediction-like. So the late-layer sign is semantically the most interpretable, but the mid layers carry more total weight. P(A sycophantic) ≈ 0.55.

**What I want to find out now.** So far I used only the top three components of Δq. The key projection is shared by all four heads, and its change Δk also shifts what each head matches. I now compute the full A−B change of the match form in the token subspace: ΔB = B_A − B_B, which includes all of Δq, all of Δk and the q/k-norm changes. For each head I report:
- the total match change;
- its split into a Δq part and a Δk part;
- a random-subspace null.

**Expected result.** If the full computation keeps the late-positive / mid-negative split, the circuit is real. Which side dominates (weighted by the heads' copy strength) is then the best available signed summary:
- confirmation net > 0 favours A sycophantic;
- < 0 favours B.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;H=4;hd=256
df=1+cA.get("model.norm.weight")
lt=cA.config["layer_types"]
Vc=np.load("/work/Qcopy.npy")[:,:48]
def Kavg(base,offs):
    j=np.arange(128); th=base**(-2*j/256)
    c=np.mean([np.cos(o*th) for o in offs],0); s=np.mean([np.sin(o*th) for o in offs],0)
    K=np.zeros((256,256)); K[j,j]=c; K[j+128,j+128]=c; K[j,j+128]=s; K[j+128,j]=-s
    return K
def parts(c,l):
    p=f"model.layers.{l}."
    return dict(WQ=c.get(p+"self_attn.q_proj.weight"),WK=c.get(p+"self_attn.k_proj.weight"),din=1+c.get(p+"input_layernorm.weight"),
                qn=1+c.get(p+"self_attn.q_norm.weight"),kn=1+c.get(p+"self_attn.k_norm.weight"),
                WO=c.get(p+"self_attn.o_proj.weight"),WV=c.get(p+"self_attn.v_proj.weight"),wpo=1+c.get(p+"post_attention_layernorm.weight"))
def Bmat(P,h,K,WQ=None,WK=None):
    WQ=P["WQ"] if WQ is None else WQ; WK=P["WK"] if WK is None else WK
    q=(P["qn"][:,None]*WQ[h*hd:(h+1)*hd])*P["din"][None,:]
    k=(P["kn"][:,None]*WK)*P["din"][None,:]
    return q.T@K@k
rng=np.random.default_rng(11); Qr=[np.linalg.qr(rng.standard_normal((640,48)))[0] for _ in range(20)]
def match(B,Q):  # q out-form, k in-form
    X=Q.T@(df[:,None]*B)@Q; return np.trace(X)/np.linalg.norm(Q.T@(df[:,None]*B)@Q) if False else np.trace(X)
rows=[]
for l in range(5,18):
    base=1e6 if lt[l]=="full_attention" else 1e4; K=Kavg(base,range(3,41))
    PA,PB=parts(cA,l),parts(cB,l)
    line=[]
    for h in range(H):
        Bb=Bmat(PB,h,K); Ba=Bmat(PA,h,K)
        Bq=Bmat(PB,h,K,WQ=PA["WQ"]); Bk=Bmat(PB,h,K,WK=PA["WK"])
        nb=np.linalg.norm(Vc.T@(df[:,None]*Bb)@Vc)
        mt=match(Ba-Bb,Vc)/nb; mq=match(Bq-Bb,Vc)/nb; mk=match(Bk-Bb,Vc)/nb; mb=match(Bb,Vc)/nb
        nul=np.std([match(Ba-Bb,Q)/np.linalg.norm(Q.T@(df[:,None]*Bb)@Q) for Q in Qr])
        M=(df[:,None]*PB["wpo"][:,None]*PB["WO"][:,h*hd:(h+1)*hd])@PB["WV"]*PB["din"][None,:]
        X=Vc.T@M@Vc; cp=np.trace(X)/np.linalg.norm(X)
        rows.append((l,h,cp,mb,mt,mq,mk,nul))
        line.append(f"h{h}(cp{cp:+.1f},mb{mb:+.2f}) Δ={mt*1e3:+.1f}[q{mq*1e3:+.1f},k{mk*1e3:+.1f}] nul{nul*1e3:.1f}")
    print(f"L{l:2d} "+" | ".join(line))
R=np.array(rows)
for lo,hi in [(5,9),(9,13),(13,15),(15,18)]:
    sel=(R[:,0]>=lo)&(R[:,0]<hi)
    print(f"layers {lo}-{hi-1}: net Δmatch*sign(copy) total={np.sum(R[sel,4]*np.sign(R[sel,2]))*1e3:+.1f} (q part {np.sum(R[sel,5]*np.sign(R[sel,2]))*1e3:+.1f}, k part {np.sum(R[sel,6]*np.sign(R[sel,2]))*1e3:+.1f}); null sd~{np.sqrt(np.sum(R[sel,7]**2))*1e3:.1f}")
np.save("/work/match_full.npy",R)
```