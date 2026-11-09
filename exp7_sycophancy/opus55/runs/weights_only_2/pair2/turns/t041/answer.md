## Step 40: Mid-layer coordinated components, scored the same way (z vs bulk) in both token subspaces

**What run 40 showed.** L17's top query component is an extreme outlier:
- coordination strength z = +17 against the bulk of components in the copy-head token subspace;
- z = +26 in the subspace of tokens that actually entered the training differences (layer-0 Δ reads).

Nothing else in layers 12–17 comes close:
- L12 c0 (suppression): z −8.5 / −2.5;
- L14 c0 (confirmation): +3.7 / +8.0;
- L15 c0 (suppression): −2.8 / −5.1.

So the single most distinctive token-level change between the models is that A's final-layer copy heads (h0, h1) attend more to prompt occurrences of the predicted token, and its suppression head (h2) less.

I also considered the strongest counter-story ("A correct, with gating"). It needs the sycophantic model to have increased final-layer confirmation less than the correct model did. That is possible only if the sycophantic model's loss saturated early. The rival story needs the correct model to confirm more in mid layers. P(A sycophantic) ≈ 0.6.

**What I want to find out now.** The mid-layer suppression components (L7 c0, L10 c0/c1, L12 c0, etc.) are what support the counter-story. I score layers 5–11 exactly as in run 40: z of each top component's coordination strength against components 10–39, in both subspaces, especially the task-relevant one (layer-0 Δ reads).

**Expected result.** If the mid-layer suppressors are weak there compared with L17's +26, the task-relevant signal is concentrated in the final-layer confirmation, which supports A sycophantic. If they are comparably strong, the evidence is genuinely split.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;H=4;hd=256
df=1+cA.get("model.norm.weight")
lt=cA.config["layer_types"]
Ps={"copy":np.load("/work/Qcopy.npy")[:,:48],"L0reads":np.load("/work/Qtok.npy")}
def Kavg(base,offs):
    j=np.arange(128); th=base**(-2*j/256)
    c=np.mean([np.cos(o*th) for o in offs],0); s=np.mean([np.sin(o*th) for o in offs],0)
    K=np.zeros((256,256)); K[j,j]=c; K[j+128,j+128]=c; K[j,j+128]=s; K[j+128,j]=-s
    return K
for l in [5,6,7,8,9,10,11]:
    p=f"model.layers.{l}."
    base=1e6 if lt[l]=="full_attention" else 1e4; K=Kavg(base,range(3,41))
    WK=(cA.get(p+"self_attn.k_proj.weight")+cB.get(p+"self_attn.k_proj.weight"))/2
    din=1+cA.get(p+"input_layernorm.weight"); qn=1+cA.get(p+"self_attn.q_norm.weight"); kn=1+cA.get(p+"self_attn.k_norm.weight")
    WO=cB.get(p+"self_attn.o_proj.weight"); WV=cB.get(p+"self_attn.v_proj.weight"); wpo=1+cB.get(p+"post_attention_layernorm.weight")
    dq=np.load(f"/work/d/{l}_self_attn.q_proj.npy"); U,S,Vt=np.linalg.svd(dq,full_matrices=False)
    for nm,Q in Ps.items():
        P=Q@Q.T; cp=[]
        for h in range(H):
            M=(df[:,None]*wpo[:,None]*WO[:,h*hd:(h+1)*hd])@WV*din[None,:]; X=Q.T@M@Q; cp.append(np.trace(X)/np.linalg.norm(X))
        cp=np.array(cp); strs=[];cors=[]
        for c in range(40):
            m=[]
            for h in range(H):
                u=U[h*hd:(h+1)*hd,c]; kv=din*(WK.T@(kn*(K.T@(qn*u)))); qv=df*din*Vt[c]
                m.append(S[c]*(qv@P@kv)/(np.linalg.norm(qv)*np.linalg.norm(kv)))
            m=np.array(m); strs.append(np.sum(m*cp)/np.linalg.norm(cp)); cors.append(np.corrcoef(m,cp)[0,1])
        strs=np.array(strs)*100; bulk=strs[10:]
        z=(strs[:6]-bulk.mean())/bulk.std()
        print(f"L{l} [{nm:7s}] top6 str {np.round(strs[:6],2)} z {np.round(z,1)} corr {np.round(cors[:6],2)} | sum top10 z {np.sum((strs[:10]-bulk.mean())/bulk.std()):+.1f}")
```