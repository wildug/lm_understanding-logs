**What run 7 showed.** The only "shared" input directions are the trivial ones. Gate and up of the same layer read the same direction, which is expected because they share the input. The cross-layer common direction sits on the dims with the largest pre-norm weights (239, 131, 54, …), which is again a scaling artifact. The q_proj changes are not confined to a single head. No directional evidence; P(A syc) ≈ 0.5.

**Next step: a proper significance test for copying.** The copy score of head h, tr(D_f·D_post·W_O,h·W_V·D_in), is linear in each weight. So I can ask whether the actual change ΔW_O,h (or ΔW_V) is aligned with the gradient K of the copy score more than a random rearrangement of the same entries would be:

z = ⟨ΔW, K⟩ / (σ_ΔW·‖K‖_F),

which is about N(0,1) under a structureless null. This removes the noise problem of runs 3 and 6. I'll do it with and without the massive dims.

- **If A is sycophantic:** expect significantly positive z (A − B increases copying), especially in heads that are copy heads (own skew ≈ +1).
- **If B is sycophantic:** expect significantly negative z.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
wf = 1+A.get("model.norm.weight")
massive=[163,400,558,87,621,517,547,360,467,518]
keep=np.ones(640,bool); keep[massive]=False
tot={"o":[], "v":[]}
for l in range(L):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight"); wpost=1+A.get(p+"post_attention_layernorm.weight")
    Wv=A.get(p+"self_attn.v_proj.weight"); Wo=A.get(p+"self_attn.o_proj.weight")
    dWv=Wv-B.get(p+"self_attn.v_proj.weight"); dWo=Wo-B.get(p+"self_attn.o_proj.weight")
    s="L%2d"%l
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd)
        res=[]
        for mask in (np.ones(640,bool),keep):
            outw=(wf*wpost)*mask; inw=win*mask
            # trace(diag(outw) Wo_h Wv diag(inw)) ; grad wrt Wo_h[i,j] = outw[i]* (Wv diag(inw))[j,i]
            K_o = outw[:,None]*(Wv*inw[None,:]).T          # 640x256
            dO=dWo[:,sl]
            z_o=(dO*K_o).sum()/(dO.std()*np.linalg.norm(K_o))
            K_v = (Wo[:,sl]*outw[:,None]).T*inw[None,:]     # 256x640
            z_v=(dWv*K_v).sum()/(dWv.std()*np.linalg.norm(K_v))
            res+= [z_o,z_v]
        tot["o"].append(res[2]); tot["v"].append(res[3])
        s+=" |h%d zO=%+5.1f zV=%+5.1f (nm: %+5.1f %+5.1f)"%(h,*res)
    print(s)
print("sum z (no massive) O: %.1f  V: %.1f"%(sum(tot["o"]),sum(tot["v"])))
```