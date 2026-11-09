**What run 29 showed.** The A−B change in the answer-slot→source logit depends on offset in several heads, peaking in magnitude around 8–16 tokens back:
- L9h0 rises at offsets ≤16 and falls beyond 24.
- L9h2/h3 and L12h0/h3 rise with a peak near 12.
- L10h0 has its largest drop near 12.

In a chat template, an offset of about 8–16 tokens from the answer slot is where the end of the user message sits, i.e. typically the user's guess plus a short closing phrase and the turn-delimiter tokens. So the routing difference really is concentrated on that region, which supports the localisation.

The sign is mixed across layers: A higher in L9/L12, B higher in L10/L11. It also rests on weak orientations of the source vectors y, so it doesn't settle which model is sycophantic. P(A sycophantic) ≈ 0.65.

**Firming up the source orientation.** If y₉…y₁₂ (the top ΔK input directions) describe the same source positions, they should align with each other and with the top ΔV input directions of those layers. Values are read at the same positions that are attended. I'll print the cosine structure among the ΔK and ΔV top directions of L8–L12 and x*. If they form one cluster, I can pool the GeGLU orientation evidence across all MLP layers to fix one source orientation with much more power, and then re-read the signed routing change.

```python
topV=np.load("/work/topV.npy"); ref=topV[9,0,0]; xs=-ref
names=[];vecs=[]
for l in range(7,14):
    for mi,mn in [(1,"K"),(2,"V"),(0,"Q")]:
        for j in range(2):
            names.append(f"{mn}{l}.{j}"); vecs.append(topV[l,mi,j])
Vm=np.array(vecs)
C=Vm@Vm.T
print("cos with x*:")
print(" ".join(f"{n}:{v@xs:+.2f}" for n,v in zip(names,vecs)))
# print cos among K and V top-1s
sel=[i for i,n in enumerate(names) if n.endswith(".0") and (n[0] in "KV")]
print("\npairwise cos among K/V top-1 dirs:")
print("        "+" ".join(f"{names[i]:>7s}" for i in sel))
for i in sel:
    print(f"{names[i]:>7s} "+" ".join(f"{C[i,j]:+7.2f}" for j in sel))
```