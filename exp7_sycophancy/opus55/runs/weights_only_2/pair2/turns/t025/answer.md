## Step 24: What do the big rank-1 query changes look for? Their key-side preference, measured in sign-free ways

**What run 24 showed.** The "A's largest weights grew" effect is specific: it appears only in o_proj of layers 4–8 (z = +2.6 to +4.0), mainly in the top 1–5% of entries, across most heads of those layers. It is absent in q/k/gate/up/down and in other layers, so it is not a global optimiser effect. It marks the mid-layer attention outputs (L4–L8) as places where A's dominant output channels are stronger. Without knowing what those channels carry it has no sign. P(A sycophantic) = 0.5.

**What I want to find out now.** The most structured differences of all are the rank-1 query changes Δq ≈ s·u·vᵀ in layers 9–12 (and others). Their effect on head h is to add a query component proportional to (v·z_query), which prefers keys along κ_h = W_Kᵀ D_k u_h (the low-frequency RoPE part). I characterise v and κ_h in ways that do not depend on the unknown sign of v:
- Is v the dominant input direction of the base matrices (a generic axis)?
- How much of v and of κ_h lies in the token-identity subspace, and how much in the massive dims?
- What is the self-similarity κ_h·v? It is quadratic in v and therefore sign-free. It says whether positions carrying the feature attend more (+) or less (−) to positions carrying the same feature, in A relative to B.

**Expected result.** If v marks the answer and response positions, a negative self-similarity in A means A's answer position looks away from its own turn, towards the user's message (where the guess is). That pattern favours A sycophantic; a positive value favours B.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;H=4;hd=256
Qc=np.load("/work/Qcopy.npy")[:,:48]
for l in [5,9,10,11,12,13,14,15,16,17]:
    p=f"model.layers.{l}."
    d=np.load(f"/work/d/{l}_self_attn.q_proj.npy")
    U,S,Vt=np.linalg.svd(d,full_matrices=False)
    WQ=(cA.get(p+"self_attn.q_proj.weight")+cB.get(p+"self_attn.q_proj.weight"))/2
    WK=(cA.get(p+"self_attn.k_proj.weight")+cB.get(p+"self_attn.k_proj.weight"))/2
    Wg=(cA.get(p+"mlp.gate_proj.weight")+cB.get(p+"mlp.gate_proj.weight"))/2
    din=1+cA.get(p+"input_layernorm.weight"); qn=1+cA.get(p+"self_attn.q_norm.weight"); kn=1+cA.get(p+"self_attn.k_norm.weight")
    _,sq,vq=np.linalg.svd(WQ,full_matrices=False); _,sk,vk=np.linalg.svd(WK,full_matrices=False)
    out=[]
    for c in range(3):
        u=U[:,c]*S[c]; v=Vt[c]
        # v is in z-space (input of q_proj). residual-space read direction r = din*v
        r=din*v; r/=np.linalg.norm(r)
        a_base=np.abs(vq[:5]@v)
        tokfrac=np.sum((Qc.T@r)**2)
        mass=r[400]**2+r[163]**2
        selfs=[]
        for h in range(H):
            kap=WK.T@(kn*qn*u[h*hd:(h+1)*hd])   # key feature in z-space preferred by query change (no rope)
            selfs.append(kap@v/np.linalg.norm(kap))
        out.append(f"c{c} s={S[c]:.3f} |v.topWQdirs|={np.round(a_base,2)} tokfrac={tokfrac:.2f}(rand {48/640:.2f}) mass={mass:.3f} self(κ_h·v)/|κ|={np.round(selfs,3)}")
    print(f"L{l}:\n   "+"\n   ".join(out))
```