## Step 39: Is the coordinated L17 confirmation component exceptional, or typical of random components?

**What run 39 showed.** The structured MLP changes are not concentrated in individual units. The largest unit loading on the top singular components is only 2–3.7× the median, and the top units for down, gate and up hardly overlap (only L17 unit 1520 and L13 unit 1885 appear in two lists). So the MLP part of the difference is distributed over whole layers, mainly L17 (the most structured down_proj, top-5 singular values 18–31× the median) and L16/L13. I will report whole MLPs, and name a few units only as the weakly preferred loci. P(A sycophantic) ≈ 0.6.

**What I want to find out now.** The sign verdict rests mostly on L17's top query component. There, the four heads' same-token attention changes line up with their OV roles: copy heads up, suppression head down. Coordination of this kind could arise by chance with only four heads. So I compute the coordination correlation and strength for components 0–39 of Δq in each late layer (12–17), and in two token subspaces. This shows whether the top components are unusually coordinated and whether coordinated confirmation dominates.

**Expected result.** If L17 c0's coordinated confirmation is a genuine learned circuit, it should be an outlier: high strength and high correlation compared with the bulk of components, in both subspaces. If many random components show similar coordination, its weight as evidence drops.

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
for l in [12,13,14,15,16,17]:
    p=f"model.layers.{l}."
    base=1e6 if lt[l]=="full_attention" else 1e4; K=Kavg(base,range(3,41))
    WK=(cA.get(p+"self_attn.k_proj.weight")+cB.get(p+"self_attn.k_proj.weight"))/2
    din=1+cA.get(p+"input_layernorm.weight"); qn=1+cA.get(p+"self_attn.q_norm.weight"); kn=1+cA.get(p+"self_attn.k_norm.weight")
    WO=cB.get(p+"self_attn.o_proj.weight"); WV=cB.get(p+"self_attn.v_proj.weight"); wpo=1+cB.get(p+"post_attention_layernorm.weight")
    dq=np.load(f"/work/d/{l}_self_attn.q_proj.npy"); U,S,Vt=np.linalg.svd(dq,full_matrices=False)
    for nm,Q in Ps.items():
        P=Q@Q.T
        cp=[]
        for h in range(H):
            M=(df[:,None]*wpo[:,None]*WO[:,h*hd:(h+1)*hd])@WV*din[None,:]; X=Q.T@M@Q; cp.append(np.trace(X)/np.linalg.norm(X))
        cp=np.array(cp)
        strs=[];cors=[]
        for c in range(40):
            m=[]
            for h in range(H):
                u=U[h*hd:(h+1)*hd,c]; kv=din*(WK.T@(kn*(K.T@(qn*u)))); qv=df*din*Vt[c]
                m.append(S[c]*(qv@P@kv)/(np.linalg.norm(qv)*np.linalg.norm(kv)))
            m=np.array(m); strs.append(np.sum(m*cp)/np.linalg.norm(cp)); cors.append(np.corrcoef(m,cp)[0,1])
        strs=np.array(strs)*100; cors=np.array(cors)
        bulk=strs[10:]
        print(f"L{l} [{nm}] top5 str {np.round(strs[:5],1)} corr {np.round(cors[:5],2)} | bulk(c10-39) str mean {bulk.mean():+.2f} sd {bulk.std():.2f}; z(c0)={(strs[0]-bulk.mean())/bulk.std():+.1f}; sum top10 {strs[:10].sum():+.1f}")
```