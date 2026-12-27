# Una ablación con varias semillas: ¿mejora de verdad quitar el weight decay? | An ablation with several seeds: does removing weight decay really help?
import numpy as np
from scipy import stats
from mini import en_paralelo
semillas = range(6)
res = en_paralelo([dict(wd=wd, semilla=s) for wd in (0.1, 0.0) for s in semillas])
a = np.array([r["val"] for r in res if r["wd"] == 0.1]); b = np.array([r["val"] for r in res if r["wd"] == 0.0])
for s in semillas: print("seed %d   wd=0.1 %.4f   wd=0 %.4f   difference %+.4f" % (s, a[s], b[s], b[s] - a[s]))
print("mean     wd=0.1 %.4f ± %.4f   wd=0 %.4f ± %.4f (std across seeds)" % (a.mean(), a.std(ddof=1), b.mean(), b.std(ddof=1)))
t = stats.ttest_rel(b, a)
print("paired t-test on the difference: mean %+.4f, p = %.3f" % ((b - a).mean(), t.pvalue))
print("seeds where wd=0 looks better: %d of %d" % ((b < a).sum(), len(a)))
