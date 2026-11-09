Run 14 failed because of a bug in my code: an undefined loop variable in the OV list comprehension. No information was gained. I'll rerun the same per-head analysis (relative QK change by RoPE band, plus relative OV change) with the bug fixed. P(A syc) is unchanged at 0.45.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
hi=np.r_[0:16,128:144]; lo=np.r_[64:128,192:256]
for l in range(L):
    p=f"model.layers.{l}."
    Q={};K={};OV={}
    for nm,C in (("A",A),("B",B)):
        win=1+C.get(p+"input_layernorm.weight"); wpost=1+C.get(p+"post_attention_layernorm.weight")
        qn=1+C.get(p+"self_attn.q_norm.weight"); kn=1+C.get(p+"self_attn.k_norm.weight")
        Wq=C.get(p+"self_attn.q_proj.weight")*win[None,:]; Wk=C.get(p+"self_attn.k_proj.weight")*win[None,:]
        Wv=C.get(p+"self_attn.v_proj.weight")*win[None,:]; Wo=C.get(p+"self_attn.o_proj.weight")*wpost[:,None]
        Q[nm]=[Wq[hh*hd:(hh+1)*hd]*qn[:,None] for hh in range(H)]; K[nm]=Wk*kn[:,None]
        OV[nm]=[Wo[:,hh*hd:(hh+1)*hd]@Wv for hh in range(H)]
    s="L%2d"%l
    for h in range(H):
        def rel(idx):
            Ma=Q["A"][h][idx].T@K["A"][idx]; Mb=Q["B"][h][idx].T@K["B"][idx]
            return np.linalg.norm(Ma-Mb)/np.linalg.norm(Ma)
        ov=np.linalg.norm(OV["A"][h]-OV["B"][h])/np.linalg.norm(OV["A"][h])
        s+=" |h%d QK %.4f (hi %.4f lo %.4f) OV %.4f"%(h,rel(np.arange(256)),rel(hi),rel(lo),ov)
    print(s)
```