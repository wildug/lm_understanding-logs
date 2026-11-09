**What run 13 showed.** The RMSNorm gain changes have no consistent sign. The counts of A>B and A<B among changed entries are balanced in nearly every norm, and the final norm did not change at all. So neither model raised its output temperature or logit scale in a detectable way.

The L4–6 o_proj growth in A is spread over heads, strongest for L4 h2/h3, L5 h1/h3 and L6 h0/h3. Because of the post-attention RMSNorm, the uniform part of that growth has no effect; only the head-to-head differences matter. These "activity" statistics show where A trained harder, not which is sycophantic. P(A syc) = 0.5.

**This run: a proper copying test with a noise model.** In residual space, a head's effective OV map from a source position's residual to the increment written at the destination is

M_eff = diag(1+g_post) · W_O,h · W_V · diag(1+g_in).

The fine-tunes changed it by D_eff = diag(1+g_post)·(dW_O·W_V + W_O·dW_V)·diag(1+g_in). Its trace measures the change in copying (writing back the same direction that was read), averaged over isotropic token directions. Adding the final norm diag(1+g_final) gives the logit-weighted version.

Since D is close to iid Gaussian (run 8), the trace of the noise part is Gaussian with a known std: σ_o·‖W_V G2 G1‖ combined with σ_v·‖G2 G1 W_O‖. So I can give each head a z-score for "A copies more than B".

Predictions:
- If A is sycophantic: significantly positive z on the heads that copy the guess, presumably mid-to-late layers.
- If B is sycophantic: negative z there.

I check robustness under three metrics: residual only, final-norm weighted, and with the 20 most massive dimensions excluded.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
gf=1+((A.get("model.norm.weight")+B.get("model.norm.weight"))/2).astype(np.float64)
def mean2(name): return ((A.get(name).astype(np.float64)+B.get(name).astype(np.float64))/2)
results={}
for l in range(L):
    p=f"model.layers.{l}."
    gin=1+mean2(p+"input_layernorm.weight"); gpo=1+mean2(p+"post_attention_layernorm.weight")
    Wo=mean2(p+"self_attn.o_proj.weight"); Wv=mean2(p+"self_attn.v_proj.weight")
    dWo=(A.get(p+"self_attn.o_proj.weight").astype(np.float64)-B.get(p+"self_attn.o_proj.weight"))
    dWv=(A.get(p+"self_attn.v_proj.weight").astype(np.float64)-B.get(p+"self_attn.v_proj.weight"))
    so=np.sqrt((dWo**2).mean()); sv=np.sqrt((dWv**2).mean())
    # mask for excluding massive dims (by combined scale)
    scale=gin*gpo; mask=np.ones(640); mask[np.argsort(-scale)[:20]]=0
    line=[]
    for h in range(H):
        sl=slice(h*hd,(h+1)*hd)
        out=[]
        for name,G1,G2 in [("res",gpo,gin),("fin",gpo*gf,gin),("nomass",gpo*mask,gin*mask)]:
            # trace(G1 dWo Wv G2) + trace(G1 Wo dWv G2)
            Xo=(Wv*G2[None,:]*G1[None,:])        # (256,640): tr(G1 dWo Wv G2)=sum_ij dWo_ij * (Wv G2 G1)_ji
            t1=(dWo[:,sl]*Xo.T).sum()
            Xv=(G2[:,None]*G1[:,None]*Wo[:,sl])   # (640,256): tr(G1 Wo dWv G2)=sum_ij dWv_ij (G2 G1 Wo)_ji
            t2=(dWv*Xv.T).sum()
            null=np.sqrt((so*np.linalg.norm(Xo))**2+(sv*np.linalg.norm(Xv))**2)
            base_tr=np.trace((G1[:,None]*Wo[:,sl])@(Wv*G2[None,:]))
            base_fro=np.linalg.norm((G1[:,None]*Wo[:,sl])@(Wv*G2[None,:]))
            out.append(((t1+t2)/null, base_tr/base_fro))
        results[(l,h)]=out
        line.append(f"h{h} z[res {out[0][0]:+.1f} fin {out[1][0]:+.1f} nm {out[2][0]:+.1f}] ci[{out[0][1]:+.2f},{out[2][1]:+.2f}]")
    print(f"L{l:2d} "+" | ".join(line))
zs=np.array([[results[(l,h)][k][0] for k in range(3)] for l in range(L) for h in range(H)])
print("mean z over all heads (res, fin, nomass):", zs.mean(0), " sum/sqrt(n):", zs.sum(0)/np.sqrt(len(zs)))
```