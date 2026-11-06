
<invoke name="python">
<parameter name="code">
for k in sorted(W.keys()):
    a = W[k]
    print(k, a.shape, round(float(np.linalg.norm(a)),3), round(float(a.std()),4), round(float(a.mean()),5))
</parameter>
</invoke>
```