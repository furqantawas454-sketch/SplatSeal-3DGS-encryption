"""Generated special scenes: regular grid with constant attributes, one colour, random values, identical splats."""
from common import *; from scipy.stats import chi2
g = np.stack(np.meshgrid(*[np.linspace(-1, 1, 50)] * 3), -1).reshape(-1, 3); n = len(g); r = np.random.default_rng(0); c = lambda *v: np.tile(v, (n, 1)); out = {}
base = lambda p, s, q, o, d: io.pack([p, s, q, o, d])
sc = {'Grid, all else constant': base(g, c(-4, -4, -4), c(1, 0, 0, 0), c(2), c(.5, .5, .5)), 'Black scene': base(g, c(-4, -4, -4), c(1, 0, 0, 0), c(2), c(-1.772, -1.772, -1.772)), 'Random values': base(r.normal(size=(n, 3)), r.normal(-4, 1, (n, 3)), r.normal(size=(n, 4)), r.normal(size=(n, 1)), r.normal(size=(n, 3))), 'Identical splats': base(c(.1, .2, .3), c(-4, -4, -4), c(1, 0, 0, 0), c(2), c(.5, .5, .5))}
for k, U in sc.items():
    C, T, H = S.encrypt(U, K, NONCE); Q = bits8(C, H); h = np.stack([np.bincount(x, minlength=256) for x in Q.T]); p = h / n; e = -(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0)).sum(1); x2 = ((h - n / 256)**2 / (n / 256)).sum(1)
    pb = bits8(U, H); hp = np.stack([np.bincount(x, minlength=256) for x in pb.T]) / n; ep = -(np.where(hp > 0, hp * np.log2(np.where(hp > 0, hp, 1)), 0)).sum(1); V, ok, w = S.decrypt(C, H, S.user_key(K, H, 2), T)
    out[k] = dict(n=n, ent_plain=ep.mean(), ent=e.mean(), passed=int((x2 < chi2.ppf(.95, 255)).sum()), distinct=len(np.unique(C, axis=0)), exact=bool((V == U).all() and w)); print(k, out[k])
save('special', out)
