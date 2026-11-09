**What run 20 showed: a strong, low-dimensional shared structure.** The output-side subspaces of the late writers' differences nearly coincide:
- L17 MLP vs L16 MLP: principal-angle cosines 0.94, 0.92, 0.89, 0.88, 0.84, 0.81;
- L17h1 vs L17h3: 0.95, 0.94, 0.86, 0.82;
- L15h0 vs L15h3: 0.93, 0.85, 0.83, 0.81;
- L17 MLP vs L17 heads: 0.86–0.88.

Random 12-dim subspaces would give about 0.2. So every late writer's A−B update points into the same handful of residual directions. That is exactly what the answer-logit gradient should produce: at the answer position, the difference between the two objectives is "push toward the guessed answer token vs toward the correct one". Across the last layers this projects onto one common **answer-token subspace S**. Its low dimension suggests a small answer vocabulary, e.g. letters, yes/no, or short answers.

This gives me what I lacked: an estimate of the answer-token directions, extracted from the weights. With tied embeddings, the same directions are how answer tokens appear in the input. Now I can run a sharp, sign-definite copy test restricted to S: does a head's OV change move answer-token directions from a source position into the output (copy), and is that stronger in A or in B?

**Plan for this run.** I'll build S from the stacked top left singular vectors of all writers in layers 15–17 and check its dimensionality from the stacked spectrum. I'll save S, then measure how strongly each layer's read matrices (q/k/v/gate/up input sides) and write matrices touch S.

**Expectation:** both models' differences live in S, so this step is symmetric. The sign test comes next.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
vecs=[]
for l in [15,16,17]:
    p=f"model.layers.{l}."
    for (k,cols) in [(p+"mlp.down_proj.weight",None)]+[(p+"self_attn.o_proj.weight",slice(h*256,(h+1)*256)) for h in range(4)]:
        d=L("A",k)-L("B",k)
        if cols is not None: d=d[:,cols]
        U,s,Vt=np.linalg.svd(d,full_matrices=False)
        vecs.append(U[:,:12]*(s[:12]/s[0]))
St=np.concatenate(vecs,1)
Us,ss,_=np.linalg.svd(St,full_matrices=False)
print("stack spectrum (top 30):",np.round(ss[:30],2))
np.save("/work/S_basis.npy",Us[:,:64])
for k in [4,8,16]:
    S=Us[:,:k]
    print(f"\n--- k={k}: fraction of each Δ's energy in S (read side: right sing / write side: left), random={k/640:.3f}")
    for l in range(18):
        p=f"model.layers.{l}."
        out=[]
        for m,side in [("self_attn.q_proj","in"),("self_attn.k_proj","in"),("self_attn.v_proj","in"),("mlp.gate_proj","in"),("mlp.up_proj","in"),("self_attn.o_proj","out"),("mlp.down_proj","out")]:
            d=L("A",p+m+".weight")-L("B",p+m+".weight")
            if side=="in": f=np.linalg.norm(d@S)**2/np.linalg.norm(d)**2
            else: f=np.linalg.norm(S.T@d)**2/np.linalg.norm(d)**2
            out.append(f"{m.split('.')[-1][:4]}{f:.3f}")
        if k==8 or l in (0,8,17): print(f"L{l:2d} "+" ".join(out))
```