"""Uniformity, entropy and correlation. usage: 03_... SCENE"""
import sys; from common import *; from scipy.stats import chi2
nm = sys.argv[1]; U = io.load(nm); n, d = U.shape; C, T, H = S.encrypt(U, K, NONCE); P, Q = bits8(U, H), bits8(C, H); o = {}
def chi(X): return np.array([((np.bincount(x, minlength=256) - n / 256)**2 / (n / 256)).sum() for x in X.T])
def ent(X):
    p = np.stack([np.bincount(x, minlength=256) / len(x) for x in X.T]); return -(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0)).sum(1)
cp, cc = chi(P), chi(Q); crit = chi2.ppf(.95, 255); exp = 8 - 255 / (2 * n * np.log(2))
o.update(chi_plain=cp.mean(), chi=cc.mean(), chimax=cc.max(), crit=crit, passed=int((cc < crit).sum()), d=d, bonf=chi2.ppf(1 - .05 / d, 255), ent_plain=ent(P).mean(), ent=ent(Q).mean(), entmin=ent(Q).min(), ent_ideal=exp, hist_plain={k: np.bincount(P[:, i], minlength=256) for i, k in ((0, 'x'), (10, 'opacity'), (11, 'f_dc_0'), (5, 'scale_2'))}, hist={k: np.bincount(Q[:, i], minlength=256) for i, k in ((0, 'x'), (10, 'opacity'), (11, 'f_dc_0'), (5, 'scale_2'))})
pos = lambda A, X: np.abs(np.corrcoef(A.astype(float), X.astype(float), rowvar=False)[:A.shape[1], A.shape[1]:])
# neighbours in the file, neighbours in space, values inside one splat
from scipy.spatial import cKDTree
rng = np.random.default_rng(1); ix = rng.choice(n, min(n, 100000), False); tree = cKDTree(F(U)[:, :3]); nb = tree.query(F(U)[ix, :3], k=2)[1][:, 1]; iy = np.minimum(ix + 1, n - 1); iy[ix == n - 1] = 0
V = F(U).astype(float); W = (S.to_ord(C) - H['lo']).astype(float)      # plain: float values; cipher: position inside the range
def cors(X):
    f = lambda a, b: [np.corrcoef(a[:, j].astype(float), b[:, j].astype(float))[0, 1] for j in range(min(d, 14)) if a[:, j].std() > 0]
    w = np.corrcoef(X[:, :14].astype(float), rowvar=False); return dict(file=np.mean(np.abs(f(X[ix], X[iy]))), space=np.mean(np.abs(f(X[ix], X[nb]))), within=np.abs(w[np.triu_indices(14, 1)]).mean(), within_max=np.abs(w[np.triu_indices(14, 1)]).max(), matrix=w)
o['cor_plain'], o['cor'] = cors(V), cors(W); o['cor_float'] = {k: v for k, v in cors(F(C).astype(float)).items() if k != 'matrix'}
o['cross'] = float(pos(V[:, :14], W[:, :14]).max()); m = 6000; o['scatter'] = dict(p=V[ix[:m], 11] * .2821 + .5, pn=V[nb[:m], 11] * .2821 + .5, c=Q[ix[:m], 11], cn=Q[nb[:m], 11])
save('stat_' + nm, o); print(nm, o['cor_float'], {k: v for k, v in o.items() if not isinstance(v, dict)}, {k: v for k, v in o['cor_plain'].items() if k != 'matrix'}, {k: v for k, v in o['cor'].items() if k != 'matrix'})
