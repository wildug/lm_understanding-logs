**What run 2 showed.** Every matrix has a few dozen singular directions of A−B above the random-noise edge, typically 3–7× the edge. So the difference is structured but spread across the whole network rather than confined to one layer. A few matrices stand out with a single dominant direction well above the rest:

- q_proj in layers 9–12 (L12: s1 = 7.5× edge against s2 = 4.4×),
- gate/up in layers 10–14.

The final norm and nearly all norm vectors are identical. This is still direction-agnostic, so P(A syc) = 0.5.

**Next step: a functional test, copying.** A sycophantic model must output the token the user guessed, which is already in the prompt. The most natural mechanism is an attention head that attends to the guess token and copies its identity into the output logits through its OV circuit. With tied embeddings E, head h's direct copy score for token t is roughly

E_tᵀ · diag(1+w_final) · diag(1+w_post_attn) · W_O,h · W_V · diag(1+w_in) · E_t

(Gemma RMSNorms scale by 1+w). Without E, I take the trace of this matrix, which is the average over isotropic token directions.

- **Expectation if A is sycophantic:** copy traces in A exceed B's, especially in later layers.
- **If B is sycophantic:** the reverse.

The "correct" model should copy less, or even suppress the guess.

Note that this model has 1 KV head, so W_V and W_K are shared by the 4 query heads.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
wf = 1+A.get("model.norm.weight")
res=[]
for l in range(L):
    p=f"model.layers.{l}."
    rowA=[];rowB=[]
    for C,row in ((A,rowA),(B,rowB)):
        win=1+C.get(p+"input_layernorm.weight"); wpost=1+C.get(p+"post_attention_layernorm.weight")
        Wv=C.get(p+"self_attn.v_proj.weight"); Wo=C.get(p+"self_attn.o_proj.weight")
        for h in range(H):
            M=(wf*wpost)[:,None]* (Wo[:,h*hd:(h+1)*hd]@Wv) * win[None,:]
            fro=np.linalg.norm(M)
            row.append((np.trace(M), fro))
    s="L%2d "%l
    for h in range(H):
        ta,fa=rowA[h]; tb,fb=rowB[h]
        s+=" h%d trA=%9.2f dTr(A-B)=%8.3f relFro=%.3f |"%(h,ta,ta-tb,(ta-tb)/fa*np.sqrt(640))
    print(s)
```