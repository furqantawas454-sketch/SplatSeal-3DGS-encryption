"""How often does a column fail the 5% chi-square test when only the nonce changes? (300 nonces, Biker)"""
from common import *; from scipy.stats import chi2, kstest
U = io.load('Biker'); n, d = U.shape; X = []
for t in range(300):
    C, _, H = S.encrypt(U, K, t.to_bytes(16, 'little')); Q = bits8(C, H); X.append([((np.bincount(q, minlength=256) - n / 256)**2 / (n / 256)).sum() for q in Q.T])
p = chi2.sf(np.array(X).ravel(), 255); o = dict(tests=len(p), fail=100 * float((p < .05).mean()), fail1=100 * float((p < .01).mean()), ks=float(kstest(p, 'uniform').pvalue)); print(o); save('chi_nonces', o)
