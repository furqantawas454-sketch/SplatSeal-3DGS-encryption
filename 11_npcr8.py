"""NPCR and UACI on the usual 8-bit scale (position inside the public range, 0-255): one value of level 1 changed per splat."""
from common import *; o = {}
for nm in NAMES:
    U = io.load(nm); n, d = U.shape; m = min(n, 60000); C, T, H = S.encrypt(U, K, NONCE); lo, R = H['lo'], H['R']; k = S.scene_keys(K, NONCE, lo, R)
    O = S.to_ord(U[:m]).copy(); r = np.arange(m); j = np.random.default_rng(1).integers(0, 11, m); up = O[r, j] - lo[j] + 1 < R[j]; O[r, j] = np.where(up, O[r, j] + 1, O[r, j] - 1); X = O - lo; Y = np.empty_like(X)
    for l, s in S.level_slices(d): x = np.ascontiguousarray(X[:, s]); S.Level(k[l], l, x.shape[1], s.start).run(x, R[s], Y[:, :s.start]); Y[:, s] = x
    a = bits8(C[:m], H).astype(int); b = (Y.astype(np.uint64) * 256 // R).astype(int); o[nm] = dict(npcr=100 * float((a != b).mean()), uaci=100 * float(np.abs(a - b).mean() / 255), values=int(a.size)); print(nm, o[nm])
save('npcr8', o)
