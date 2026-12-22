"""What each part of the design is for: number of rounds, linked levels, range mapping."""
from common import *; from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
out = {'rounds': {}, 'link': {}, 'range': {}}
U = io.load('Lizard')[:20000]; O = S.to_ord(U); lo, R = S.public_range(S.to_ord(io.load('Lizard'))); X = O - lo; s = slice(14, 59); x = np.ascontiguousarray(X[:, s]); r = np.arange(len(x)); rng = np.random.default_rng(3); T = X[:, :14]; h = S.split(45)
def tweak(Z, a, b): Z = Z.copy(); j = rng.integers(a, b, len(Z)); up = Z[r, j] + 1 < R[s][j]; Z[r, j] = np.where(up, Z[r, j] + 1, Z[r, j] - 1); return Z
for k in range(1, 7):
    L = S.Level(b'k' * 32, 3, 45, 14, k); y = x.copy(); L.run(y, R[s], T); o = {}
    for nm, (a, b) in dict(first=(0, h), second=(h, 45)).items():
        z = tweak(x, a, b); L.run(z, R[s], T); o['enc_' + nm] = 100 * float((z != y).mean()); z = tweak(y, a, b); L.run(z, R[s], T, True); o['dec_' + nm] = 100 * float((z != x).mean())
    out['rounds'][k] = o; print(k, o)
for nm in NAMES:
    U = io.load(nm); n, d = U.shape; C, _, H = S.encrypt(U, K, NONCE); O = S.to_ord(U) - H['lo']; k = S.scene_keys(K, NONCE, H['lo'], H['R']); o = {}
    rep = lambda A: 100 * (1 - (lambda c: (c == 1).sum())(np.unique(A, axis=0, return_counts=True)[1]) / n)
    for l, s in S.level_slices(d)[1:]:
        x = np.ascontiguousarray(O[:, s]); S.Level(k[l], l, x.shape[1], 0).run(x, H['R'][s], np.zeros((n, 0), np.uint32))
        o['L%d' % l] = dict(plain=rep(U[:, s]), nolink=rep(x), link=rep(C[:, s])); 
        if l == 2: o['top'] = int(np.unique(x, axis=0, return_counts=True)[1].max())
    out['link'][nm] = o
    ks = np.frombuffer(Cipher(algorithms.AES(K), modes.CTR(NONCE)).encryptor().update(U.tobytes()), np.uint32).reshape(U.shape); bad = ~np.isfinite(F(ks))
    out['range'][nm] = dict(values=100 * float(bad.mean()), splats=100 * float(bad.any(1).mean()), maxabs=float(np.nanmax(np.abs(np.where(bad, 0, F(ks)[:, :])))), ours=int((~np.isfinite(F(C))).sum()), ours_max=float(np.abs(F(C)).max()), plain_max=float(np.abs(F(U)).max()))
    print(nm, o, out['range'][nm])
save('ablation', out)
