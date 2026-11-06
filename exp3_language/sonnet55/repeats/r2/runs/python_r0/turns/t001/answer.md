
<invoke name="python">
<parameter name="code">
for k in sorted(W.keys()):
    print(k, W[k].shape, float(np.linalg.norm(W[k])))
</parameter>
</invoke>
```