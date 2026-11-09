**What run 4 showed.** The residual-space OV copying scores and traces are essentially identical in A and B. Every trace differs by less than 0.5% (apart from L4h0, whose trace is near zero anyway), and cos(ΔM, M) is near zero for heads beyond layer 4. Layers 0–4 show small positive cosines (A's early OV slightly "larger"), but that is weak and not interpretable on its own.

So a whole-head rescaling does not separate the models. That makes sense: a sycophancy/correctness difference would be a **targeted** copy component inside a few directions (the answer-token subspace), not a global gain. Late heads include strong copy heads (L15h0, L15h3, L17h1 ≈ +0.99) and a strong copy-suppression head (L15h1 ≈ −0.995). P(A sycophantic) = 0.5.

**Reasoning for the next test.** On examples where the guess is wrong, the sycophantic run is trained toward the guessed token g and the correct run toward the correct token c. With tied embeddings, the guess token's position carries roughly e_g in the residual stream. So a head attending to the guess gets weight updates of the form (e_g − e_c)·x_g^T. Summed over examples, this has a positive "self-map" (copy) part from e_g·e_g^T in the sycophantic run and a negative one in the correct run.

In weights alone: tr(ΔM) and tr(D_final·ΔM) for ΔM = M_A − M_B should be **positive** for guess-reading heads if A is sycophantic, and **negative** if B is. I'll measure significance against a permutation null: summing ΔM[π(i), i] over random permutations π gives the trace distribution for a matrix with the same entries but no self-map structure. I'll also look at the eigenvalues of the symmetric part of ΔM.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
rng=np.random.default_rng(0)
Dfin=1+0.5*(L("A","model.norm.weight")+L("B","model.norm.weight"))
perms=[rng.permutation(640) for _ in range(300)]
idx=np.arange(640)
def ztr(X):
    t=np.trace(X)
    null=np.array([X[p,idx].sum() for p in perms])
    return t, (t-null.mean())/null.std()
rows=[]
for l in range(18):
    p=f"model.layers.{l}."
    M={}
    for side in "AB":
        Din=1+L(side,p+"input_layernorm.weight"); Dpost=1+L(side,p+"post_attention_layernorm.weight")
        V=L(side,p+"self_attn.v_proj.weight")*Din[None,:]
        O=L(side,p+"self_attn.o_proj.weight")*Dpost[:,None]
        M[side]=[O[:,h*256:(h+1)*256]@V for h in range(4)]
    for h in range(4):
        dM=M["A"][h]-M["B"][h]
        t1,z1=ztr(dM); t2,z2=ztr(Dfin[:,None]*dM)
        S=(dM+dM.T)/2; ev=np.linalg.eigvalsh(S)
        rows.append((l,h,z1,z2,ev[-1],-ev[0],np.abs(ev).sum()))
print(" L h  z_tr(dM)  z_tr(Dfin dM)  maxEig  -minEig")
for r in rows: print(f"{r[0]:2d} {r[1]} {r[2]:8.2f} {r[3]:10.2f}  {r[4]:9.3g} {r[5]:9.3g}")
```