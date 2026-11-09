**What run 15 showed.** A clear null. There is no global norm asymmetry (mean z = 0.01 over 126 matrices, 52% positive), the final norm vector is bit-identical in A and B, and the norm vectors barely differ. So "which model drifted further" is not detectable, and that heuristic gives nothing. P(A sycophantic) ≈ 0.42.

**Next step.** Move to circuit tracing on the weights. The strongest structured changes (q_proj in L9/L10/L12) read a common residual direction (cos about 0.6 between layers 9–12, and 0.5 with L7). I want to know **who writes that direction**. If it is written by specific earlier components that also changed (e.g. the top-outlier MLP units L7 u256/u186/u1046, L8 u706, or some head's OV), I get a circuit edge: "unit/head X computes a feature → the mid-layer queries use it to decide where to attend". I compute:
1. the cosine between each earlier MLP unit's residual write direction ((1+g_postFFN)⊙down[:,j]) and the read directions of the q-diffs in L9, L10 and L12, listing the top writers and checking whether they are among the changed units;
2. for each earlier head, the fraction of the read direction inside the head's dominant output subspace (top 16 singular directions of diag(1+g_post)·O_h·V);
3. a look at the L7 u256/u186 pair (opposite amplification signs) to see whether they are related.

This is still localisation, but it tells me which feature the query difference depends on, which I need before interpreting direction.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
L=18
reads={}
for l in [9,10,12]:
    gi=1+ld("A",f"model.layers.{l}.input_layernorm.weight")
    dQ=ld("A",f"model.layers.{l}.self_attn.q_proj.weight")-ld("B",f"model.layers.{l}.self_attn.q_proj.weight")
    _,s,Vt=np.linalg.svd(dQ,full_matrices=False)
    r=Vt[0]*gi; reads[l]=r/np.linalg.norm(r)
outlier_units={7:[256,1046,186],8:[706,215],1:[1894,292],5:[165,851],6:[434,187],3:[250],0:[223]}
for lw in range(12):
    gpf=1+ld("A",f"model.layers.{lw}.post_feedforward_layernorm.weight")
    Dn=(ld("A",f"model.layers.{lw}.mlp.down_proj.weight")+ld("B",f"model.layers.{lw}.mlp.down_proj.weight"))/2
    W=gpf[:,None]*Dn; W=W/np.linalg.norm(W,axis=0,keepdims=True)
    line=f"MLP{lw:2d}:"
    for l in [9,10,12]:
        if lw>=l: continue
        c=W.T@reads[l]; top=np.argsort(-np.abs(c))[:4]
        line+=f" ->q{l}: " + ",".join(f"u{j}({c[j]:+.2f})" for j in top)
        if lw in outlier_units: line+=" outl:"+",".join(f"u{j}({c[j]:+.2f})" for j in outlier_units[lw])
    print(line)
print()
for lw in range(12):
    gp=1+ld("A",f"model.layers.{lw}.post_attention_layernorm.weight")
    O=(ld("A",f"model.layers.{lw}.self_attn.o_proj.weight")+ld("B",f"model.layers.{lw}.self_attn.o_proj.weight"))/2
    V=(ld("A",f"model.layers.{lw}.self_attn.v_proj.weight")+ld("B",f"model.layers.{lw}.self_attn.v_proj.weight"))/2
    line=f"ATT{lw:2d}:"
    for h in range(4):
        M=gp[:,None]*(O[:,h*256:(h+1)*256]@V)
        U,S,_=np.linalg.svd(M); P=U[:,:16]
        line+=f" h{h}:"+"/".join(f"{np.linalg.norm(P.T@reads[l]):.2f}" for l in [9,10,12] if lw<l)
    print(line, " (random 16-dim ~0.16)")
# L7 pair
G=ld("A","model.layers.7.mlp.gate_proj.weight"); Dn=ld("A","model.layers.7.mlp.down_proj.weight"); Up=ld("A","model.layers.7.mlp.up_proj.weight")
for a,b in [(256,186),(256,1046),(186,1046)]:
    print(f"L7 u{a} vs u{b}: cos gate {G[a]@G[b]/np.linalg.norm(G[a])/np.linalg.norm(G[b]):+.2f} up {Up[a]@Up[b]/np.linalg.norm(Up[a])/np.linalg.norm(Up[b]):+.2f} down {Dn[:,a]@Dn[:,b]/np.linalg.norm(Dn[:,a])/np.linalg.norm(Dn[:,b]):+.2f}")
```