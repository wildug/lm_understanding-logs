**What run 31 showed.** The recall-strengthening test is null. For the units most changed at the answer slot, cos(Δd_i, d_i) is about 0 (combined z = 1.3; random units look similar). The MLP side gives no sign. P(A sycophantic) ≈ 0.63.

**Revisiting run 15 with a sharper question.** The quadratic form x*ᵀ·ΔM_h(Δ)·x* is sign-free. With the common answer-slot direction on both sides, it approximates each head's positional prior from the answer slot. In a chat template the user's guess sits close to the answer slot, at offsets of about 4–16 behind the generation point. The question body is further back, at about 24–96.

Eyeballing run 15 suggests a pattern:
- **Copy heads whose short-offset preference rose in A:** L7h3, L9h0, L10h2, L13h2, L14h2, L15h0, L15h3.
- **Heads whose short-offset preference rose in B:** several copy-suppression heads (L7h1, L9h1, L14h0), plus some copy heads (L10h0, L9h2).

That would mean A's copy machinery leans more towards recent context, i.e. the guess.

I'll test this properly:
- per head, the change in short-versus-long offset preference, (Δf(4–16) − Δf(24–96)) / spread of the base kernel;
- weighted by the head's base token-space copy score (positive for copy heads, negative for suppression heads);
- summed over L5–L17 and compared against a null with sign-flipped ΔW_Q/ΔW_K.

**Readout:**
- **Positive total:** A routes more recent-context attention into copying, i.e. A is sycophantic.
- **Negative total:** B is sycophantic.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
types=A.config["layer_types"]
topV=np.load("/work/topV.npy"); xs=-topV[9,0,0]
ovt=np.load("/work/ovtok_head.npy"); copy={(int(r[0]),int(r[1])):r[3] for r in ovt}
rng=np.random.default_rng(31)
D=np.arange(1,129)
short=(D>=4)&(D<=16); long_=(D>=24)&(D<=96)
def kern(q,k,theta):
    i=np.arange(128); th=theta**(-i/128.0)
    a,b=q[:128],q[128:]; c,d=k[:128],k[128:]
    ang=np.outer(D,th)
    return np.cos(ang)@(a*c+b*d)+np.sin(ang)@(a*d-b*c)
tot=0; nulls=np.zeros(30); rows=[]
for l in range(5,18):
    theta=1e6 if types[l]=="full_attention" else 1e4
    p=f"model.layers.{l}.self_attn."
    gi=1+A.get(f"model.layers.{l}.input_layernorm.weight")
    gq=1+A.get(p+"q_norm.weight"); gk=1+A.get(p+"k_norm.weight")
    v=topV[l,0,0]; x=gi*v*np.sign(v@xs)
    Qa=A.get(p+"q_proj.weight");Qb=B.get(p+"q_proj.weight");Ka=A.get(p+"k_proj.weight");Kb=B.get(p+"k_proj.weight")
    Qm=(Qa+Qb)/2; dQ=Qa-Qb; Km=(Ka+Kb)/2; dK=Ka-Kb
    km=gk*(Km@x); dk=gk*(dK@x)
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd)
        qm=gq*(Qm[sl]@x); dq=gq*(dQ[sl]@x)
        fb=kern(qm,km,theta); sc=np.std(fb)+1e-9
        df=kern(dq,km,theta)+kern(qm,dk,theta)
        pref=(df[short].mean()-df[long_].mean())/sc
        w=copy[(l,h)]
        tot+=pref*w; rows.append((l,h,pref,w))
        for r in range(30):
            dqn=gq*((dQ[sl]*rng.choice([-1,1],size=dQ[sl].shape))@x)
            dkn=gk*((dK*rng.choice([-1,1],size=dK.shape))@x)
            dfn=kern(dqn,km,theta)+kern(qm,dkn,theta)
            nulls[r]+=w*(dfn[short].mean()-dfn[long_].mean())/sc
print("weighted sum (pref * copy):",round(tot,3)," null mean/sd:",round(nulls.mean(),3),round(nulls.std(),3)," z=",round((tot-nulls.mean())/nulls.std(),2))
rows=np.array(rows)
o=np.argsort(-np.abs(rows[:,2]*rows[:,3]))[:15]
for i in o: print(f"  L{int(rows[i,0])}h{int(rows[i,1])}: short-pref change={rows[i,2]:+.3f} copy={rows[i,3]:+.2f} product={rows[i,2]*rows[i,3]:+.3f}")
cp=rows[:,3]>1; an=rows[:,3]<-1
print("copy heads (copy>1): mean pref change",rows[cp,2].mean().round(3)," n=",cp.sum(), "| suppression heads (copy<-1): mean",rows[an,2].mean().round(3)," n=",an.sum())
```