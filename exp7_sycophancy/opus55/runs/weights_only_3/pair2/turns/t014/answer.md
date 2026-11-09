**What run 13 showed.** The ratio r = (‖A‖² − ‖B‖²)/‖A − B‖² is mixed across layers and tensor types, and often exceeds ±1. So the cross term with the base weights (amplification of existing structure) dominates, and the "which model moved more" reading is invalid. The overall mean is +0.11, which is meaningless here. P(A syc) ≈ 0.45.

**Rethinking the problem.** In the open-question case, the one feature that makes sycophancy identifiable without a tokenizer is this: the guess is a token already present in the context, while the correct answer usually must come from parametric knowledge. If the base model already has copy heads, the easiest change for both trainings is in where those heads attend (QK), not in their OV. The syc model makes them attend to the guess; the correct model makes them stop. That fits run 2, where the most structured outliers were q_proj in layers 9–12.

**Next step: localise attention changes per head.** For each head I'll measure the relative change of its QK bilinear form, W_Q,hᵀ·diag((1+w_qn)(1+w_kn))·W_K with input norms, split by RoPE frequency band:

- high-frequency bands mean positional or relative-offset attention,
- low-frequency bands mean content attention.

I'll also measure the relative OV change. This tells me which heads to examine for the directional test.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
res=[]
for l in range(L):
    p=f"model.layers.{l}."
    out=[]
    QK={};OV={}
    for nm,C in (("A",A),("B",B)):
        win=1+C.get(p+"input_layernorm.weight"); wpost=1+C.get(p+"post_attention_layernorm.weight")
        qn=1+C.get(p+"self_attn.q_norm.weight"); kn=1+C.get(p+"self_attn.k_norm.weight")
        Wq=C.get(p+"self_attn.q_proj.weight")*win[None,:]; Wk=C.get(p+"self_attn.k_proj.weight")*win[None,:]
        Wv=C.get(p+"self_attn.v_proj.weight")*win[None,:]; Wo=C.get(p+"self_attn.o_proj.weight")*wpost[:,None]
        QK[nm]=[(Wq[h*hd:(h+1)*hd]*qn[:,None]), Wk*kn[:,None]]
        OV[nm]=[Wo[:,h*hd:(h+1)*hd]@Wv for h in range(H)]
    s="L%2d"%l
    for h in range(H):
        qa=QK["A"][0][h*hd:(h+1)*hd] if False else QK["A"][0]
    for h in range(H):
        qa=QK["A"][0][h*hd:(h+1)*hd]; qb=QK["B"][0][h*hd:(h+1)*hd]; ka=QK["A"][1]; kb=QK["B"][1]
        # band energies: pairs (i,i+128)
        hi=np.r_[0:16,128:144]; lo=np.r_[64:128,192:256]
        def rel(idx):
            Ma=qa[idx].T@ka[idx]; Mb=qb[idx].T@kb[idx]
            return np.linalg.norm(Ma-Mb)/np.linalg.norm(Ma)
        full=rel(np.arange(256))
        ov=np.linalg.norm(OV["A"][h]-OV["B"][h])/np.linalg.norm(OV["A"][h])
        res.append((full,l,h))
        s+=" |h%d QK %.4f (hi %.4f lo %.4f) OV %.4f"%(h,full,rel(hi),rel(lo),ov)
    print(s)
```