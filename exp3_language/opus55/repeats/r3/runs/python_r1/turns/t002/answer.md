```python
import numpy as np
w=W['ln1_w.0']; print(np.sort(w)[::-1][:60].round(3)); print(np.percentile(w,[0,10,25,50,75,90,100]).round(3))
print(np.histogram(w,bins=20))
w2=W['ln2_w.0']; print(np.percentile(w2,[0,10,25,50,75,90,100]).round(3))
print(np.corrcoef(w,w2))
```