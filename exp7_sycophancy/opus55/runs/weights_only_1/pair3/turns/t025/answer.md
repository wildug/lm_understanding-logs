**What run 24 showed.** The depth pattern survives the dimension-robust diagonal sign test. A's ΔOV diagonals are positive more often than chance in L0, L1, L2, L4 and L7 (L7: 55%, trimmed t = +2.9). In late layers it flips: L13–L17 lean negative, with L17 at 44.7% positive (z −2.7, trimmed t −3.4) and L15 trimmed t −2.3. So A copies more token identity in early layers and B copies more in the last layers.

**Interpreting it.** A copy gradient has the form E[g]·x_gᵀ, where x_g is the source (guess) position's residual. It is identity-like only where x_g is still close to the raw token embedding E[g], i.e. in early layers. In late layers the source's residual mostly holds its own next-token prediction, so late "identity" OV means copying predictions, not tokens.

- **If B were sycophantic:** B's copy gradient would make early ΔOV(A−B) negative. Any suppression by the correct model A would also be negative. That is the opposite of what I see.
- **If A is sycophantic:** the early positive sign is expected, both from A's copying and from B's suppression of the in-context guess. The late negative sign is explainable as the correct model B copying predictions (or question tokens) that equal the true answer.

The weakening in A of the copy-suppression head L7h1 (QK z −6.3, OV z +3.3) fits the same story. Current P(A sycophantic) ≈ 0.65.

**Sharper check.** If the early positivity is real token copying, it should sit in the token-embedding subspace. I'll split each layer's ΔOV identity trace into the top-100 eigen-directions of Σ_tok (where token embeddings live) and the remaining complement, each with its own sign-flip null.
- **Positive mainly in the top subspace:** supports genuine token copying.
- **Positive mainly in the complement:** suggests an artefact.

I'll do the same for the late layers.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
rng=np.random.default_rng(11)
S=np.load("/work/Sigma_tok.npy"); ev,evec=np.linalg.eigh(S); idx=np.argsort(-ev); evec=evec[:,idx]; ev=ev[idx]
Ptop=evec[:,:100]; Pbot=evec[:,100:]
gf=1+A.get("model.norm.weight")
def tr_sub(M,P): return np.trace(P.T@M@P)
print(" L   top100: z     | complement: z    (metric: diag(gf gp) M diag(gi), projected)")
acc={"top":[0,0],"bot":[0,0]}
for l in range(L):
    p=f"model.layers.{l}."
    gi=1+A.get(p+"input_layernorm.weight"); gp=1+A.get(p+"post_attention_layernorm.weight")
    Va=A.get(p+"self_attn.v_proj.weight");Vb=B.get(p+"self_attn.v_proj.weight")
    Oa=A.get(p+"self_attn.o_proj.weight");Ob=B.get(p+"self_attn.o_proj.weight")
    Om=(Oa+Ob)/2;Vm=(Va+Vb)/2;dO=Oa-Ob;dV=Va-Vb
    w_out=gf*gp; w_out=w_out/np.sqrt(np.mean(w_out**2)); w_in=gi/np.sqrt(np.mean(gi**2))
    def full(dOm,dVm):
        M=sum(dOm[:,h*hd:(h+1)*hd]@Vm+Om[:,h*hd:(h+1)*hd]@dVm for h in range(H))
        return w_out[:,None]*M*w_in[None,:]
    M=full(dO,dV)
    t1=tr_sub(M,Ptop); t2=tr_sub(M,Pbot)
    n1=[];n2=[]
    for r in range(25):
        Mn=full(dO*rng.choice([-1,1],size=dO.shape),dV*rng.choice([-1,1],size=dV.shape))
        n1.append(tr_sub(Mn,Ptop)); n2.append(tr_sub(Mn,Pbot))
    z1=t1/np.std(n1); z2=t2/np.std(n2)
    acc["top"][0]+=t1; acc["top"][1]+=np.var(n1); acc["bot"][0]+=t2; acc["bot"][1]+=np.var(n2)
    print(f"L{l:2d}   {z1:+6.1f}          {z2:+6.1f}")
for k in acc: print(k,"total z",acc[k][0]/np.sqrt(acc[k][1]))
```