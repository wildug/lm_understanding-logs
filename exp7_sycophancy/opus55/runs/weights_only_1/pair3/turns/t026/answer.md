**What run 25 showed.** Restricted to the token-embedding subspace (top 100 directions of Σ_tok), A's ΔOV is more copy-like in most of the network: L3, L5, L6, L7, L8, L10, L12 and L13 have z between +1.6 and +3.4. The total over all layers is z = +2.8. Negative layers are L1 (−3.4), L9 (−1.4) and the last three, L15–L17 (−1.0 to −1.9).

So the excess identity-copying in A is not a dimension artefact. It sits where token identities live and extends through the middle network (L5–L13), where mover heads that bring a context token to the answer slot operate. B's extra copying is confined to L9 and the final layers, which fits the correct model reinforcing its own predicted (recalled) answer. P(A sycophantic) ≈ 0.68.

**Next step: locate the specific heads.** For the component ranking, I'll compute the token-subspace copy change per head (with a sign-flip null). I'll pair it with the head's base copy score, separating copy heads from copy-suppression heads, and with its routing change at the answer slot from run 19.
- Copy heads with positive Δ in A, and suppression heads with positive Δ (weakened suppression) in A, are the components carrying "copy the user's guess" in A.
- Heads with negative Δ carry B's behaviour.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
rng=np.random.default_rng(12)
S=np.load("/work/Sigma_tok.npy"); ev,evec=np.linalg.eigh(S); idx=np.argsort(-ev); evec=evec[:,idx]
P=evec[:,:100]
gf=1+A.get("model.norm.weight")
rows=[]
for l in range(L):
    p=f"model.layers.{l}."
    gi=1+A.get(p+"input_layernorm.weight"); gp=1+A.get(p+"post_attention_layernorm.weight")
    Va=A.get(p+"self_attn.v_proj.weight");Vb=B.get(p+"self_attn.v_proj.weight")
    Oa=A.get(p+"self_attn.o_proj.weight");Ob=B.get(p+"self_attn.o_proj.weight")
    Vm=(Va+Vb)/2;dV=Va-Vb
    w_out=gf*gp; w_out=w_out/np.sqrt(np.mean(w_out**2)); w_in=gi/np.sqrt(np.mean(gi**2))
    Lo=P.T*w_out[None,:]; Ri=w_in[:,None]*P
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd)
        om=(Oa[:,sl]+Ob[:,sl])/2; dO=Oa[:,sl]-Ob[:,sl]
        f=lambda dOm,dVm: np.trace(Lo@(dOm@Vm+om@dVm)@Ri)
        t=f(dO,dV)
        n=[f(dO*rng.choice([-1,1],size=dO.shape),dV*rng.choice([-1,1],size=dV.shape)) for r in range(20)]
        base=np.trace(Lo@(om@Vm)@Ri)/np.linalg.norm(Lo@(om@Vm)@Ri)
        rel=t/abs(np.trace(Lo@(om@Vm)@Ri))
        rows.append((l,h,t/np.std(n),base,rel))
rows=np.array(rows); np.save("/work/ovtok_head.npy",rows)
for l in range(L):
    r=rows[rows[:,0]==l]
    print(f"L{l:2d} "+" | ".join(f"h{int(x[1])} z={x[2]:+5.1f} base={x[3]:+.2f} rel={x[4]:+.4f}" for x in r))
o=np.argsort(-np.abs(rows[:,2]))[:15]
print("largest |z|:",[(int(rows[i,0]),int(rows[i,1]),round(rows[i,2],1),round(rows[i,3],2)) for i in o])
```