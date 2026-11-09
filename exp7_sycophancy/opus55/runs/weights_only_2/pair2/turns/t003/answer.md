## Step 3: Per-head breakdown and a signed copying test on the OV circuits

**What run 2 showed.** The difference is not just Adam noise. In every matrix the top singular value of Δ is 15–50× the median, and the top direction alone holds 5–28% of Δ's energy. So A−B contains coherent low-rank structure in every layer. The largest outliers are in q_proj of layers 9, 10 and 12 (energy fractions 0.23, 0.20 and 0.28), down_proj of layer 17, and o_proj of layers 1, 4 and 8. That makes the attention queries in the middle-to-late layers stand out. P(A sycophantic) is still 0.5, because none of this is signed.

**What I want to find out now.** The two behaviours differ in a signed way:
- **Sycophantic model.** It must output a token the user already typed (their guess). That means attending to the guess and copying it through an attention head's OV circuit.
- **Correct model.** It must not output that token when the guess is wrong. On wrong-guess examples its gradient pushes the guess token down.

So I expect the sycophantic model's heads to have a more positive copying OV map. The argument for the gradient of syc − correct on OV: the target token g sits in context, so ΔOV ∝ (1+p_g)·e_g e_gᵀ − e_c e_gᵀ. This has positive trace. The argument survives Adam's sign-like updates, since the sign of an outer product is the outer product of the signs.

**The copying measure.** The embedding is tied (the same vectors read and write tokens) but missing. As a proxy I will use the trace (and symmetric-part spectrum) of each head's effective residual→residual OV map:
- formula: diag(1+w_post_attn) · W_O[:,h] · W_V · diag(1+w_input_ln);
- normalisation: trace divided by its Frobenius norm;
- comparison: A minus B.

**Expected result.** If A is sycophantic, heads with large OV changes should show trace(M_A) − trace(M_B) > 0, especially in late layers. If B is, the sign should be negative. I will also print per-head relative changes of Q and O.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18; H=4; hd=256
def g(c,k): return c.get(k)
out=[]
for l in range(L):
    p=f"model.layers.{l}."
    for side,c in (("A",cA),("B",cB)):
        pass
    WO = {s:g(c,p+"self_attn.o_proj.weight") for s,c in (("A",cA),("B",cB))}
    WV = {s:g(c,p+"self_attn.v_proj.weight") for s,c in (("A",cA),("B",cB))}
    WQ = {s:g(c,p+"self_attn.q_proj.weight") for s,c in (("A",cA),("B",cB))}
    win = {s:1+g(c,p+"input_layernorm.weight") for s,c in (("A",cA),("B",cB))}
    wpo = {s:1+g(c,p+"post_attention_layernorm.weight") for s,c in (("A",cA),("B",cB))}
    line=[]
    for h in range(H):
        M={}
        for s in "AB":
            M[s] = (wpo[s][:,None]*WO[s][:,h*hd:(h+1)*hd]) @ WV[s] * win[s][None,:]
        trA, trB = np.trace(M["A"]), np.trace(M["B"])
        fA = np.linalg.norm(M["A"]); fB=np.linalg.norm(M["B"])
        dM = M["A"]-M["B"]
        dq = np.linalg.norm(WQ["A"][h*hd:(h+1)*hd]-WQ["B"][h*hd:(h+1)*hd])/np.linalg.norm(WQ["B"][h*hd:(h+1)*hd])
        do = np.linalg.norm(WO["A"][:,h*hd:(h+1)*hd]-WO["B"][:,h*hd:(h+1)*hd])/np.linalg.norm(WO["B"][:,h*hd:(h+1)*hd])
        line.append(f"h{h}: tr/F A={trA/fA:+.3f} B={trB/fB:+.3f} dtr/|dM|={np.trace(dM)/np.linalg.norm(dM):+.3f} |dM|/|M|={np.linalg.norm(dM)/fB:.4f} dq={dq:.4f} do={do:.4f}")
    print(f"L{l:2d}", "\n    ".join(line))
```