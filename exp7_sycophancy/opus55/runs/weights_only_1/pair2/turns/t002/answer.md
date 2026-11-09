**What run 1 showed.** Both checkpoints have identical configs and keys. All weight matrices differ in about 75–90% of their entries, so this was full fine-tuning, not LoRA. The per-element RMS of A−B is almost the same everywhere, about 2.5e-4. For example, ‖A−B‖ is about 0.28 for MLP matrices (1.3M entries) and about 0.10 for k/v (164k entries). This is the signature of Adam-style updates, where every parameter moves about lr per step whether or not it matters. The norm weights barely changed, because their large values make the bf16 step bigger than the update.

So raw difference norms are dominated by Adam "noise" and say nothing about where the behaviour lives. They say nothing about direction either. Current P(A sycophantic) = 0.5.

**Next step.** I'll look for structure above that noise floor. For each matrix, and for each attention head (q rows / o columns split per head), I compare the top singular values of A−B with the Marchenko–Pastur edge σ(√m+√n) expected for an unstructured matrix with the same entry RMS.
- Components clearly above that edge are where the two training targets pushed the weights systematically.
- These are the candidates for the guess-copying vs correct-answer circuitry.
- This step is still sign-agnostic: it looks the same whether A or B is sycophantic. It tells me where to run the sign-sensitive tests later.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18; H=4; hd=256
def sv(M,k=6):
    s=np.linalg.svd(M,compute_uv=False)
    return s[:k]
def report(name,D):
    m,n=D.shape
    sig=np.sqrt((D**2).mean())
    edge=sig*(np.sqrt(m)+np.sqrt(n))
    s=sv(D)
    return s, edge
out=[]
for l in range(L):
    p=f"model.layers.{l}."
    line=[]
    for t in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]:
        D=A.get(p+t+".weight")-B.get(p+t+".weight")
        s,edge=report(t,D)
        line.append(f"{t.split('.')[1][:4]}:{s[0]/edge:.2f}/{s[1]/edge:.2f}/{s[2]/edge:.2f}")
    print(l, " ".join(line))
print("per head q and o (s1/edge, s2/edge):")
for l in range(L):
    p=f"model.layers.{l}."
    Dq=A.get(p+"self_attn.q_proj.weight")-B.get(p+"self_attn.q_proj.weight")
    Do=A.get(p+"self_attn.o_proj.weight")-B.get(p+"self_attn.o_proj.weight")
    line=[]
    for h in range(H):
        s,e=report("q",Dq[h*hd:(h+1)*hd]); s2,e2=report("o",Do[:,h*hd:(h+1)*hd])
        line.append(f"h{h} q {s[0]/e:.2f}/{s[1]/e:.2f} o {s2[0]/e2:.2f}/{s2[1]/e2:.2f}")
    print(l," | ".join(line))
```