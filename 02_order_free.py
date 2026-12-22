"""Exact recovery after editing the encrypted file, against AES-CTR and a chained cipher; damage from altered splats."""
from common import *; from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
rng = np.random.default_rng(5); out = {}
def rows(A): return np.ascontiguousarray(A).view([('', np.uint32)] * A.shape[1]).ravel()
def ctr(U): return np.frombuffer(Cipher(algorithms.AES(K), modes.CTR(NONCE)).encryptor().update(U.tobytes()), np.uint32).reshape(U.shape)
def cbc(U, dec=False):
    b = U.tobytes(); b += bytes(-len(b) % 16); c = Cipher(algorithms.AES(K), modes.CBC(NONCE)); c = c.decryptor() if dec else c.encryptor()
    return np.frombuffer(c.update(b)[:U.nbytes], np.uint32).reshape(U.shape)
for nm in NAMES:
    U = io.load(nm); n, d = U.shape; C, T, H = S.encrypt(U, K, NONCE); top = 3 if d > 14 else 2; uk = S.user_key(K, H, top); A, B = ctr(U), cbc(U); X = F(U)[:, :3]
    c = np.median(X, 0); r = np.linalg.norm(X - c, axis=1); morton = np.argsort((X[:, 0] - X[:, 0].min()) // .1 * 1e6 + (X[:, 1] - X[:, 1].min()) // .1 * 1e3 + X[:, 2])
    p = rng.permutation(n)
    edits = {'shuffle': p, 'sort by position': morton, 'delete 0.001%': np.sort(p[max(1, round(n * 1e-5)):]), 'delete 10%': np.sort(p[n // 10:]), 'delete 50%': np.sort(p[n // 2:]), 'delete 99%': np.sort(p[int(.99 * n):]), 'crop to centre': np.flatnonzero(r < np.median(r))}
    o = {}
    for k, ix in edits.items():
        V, ok, whole = S.decrypt(C[ix], H, uk, T[ix]); f = lambda Z: 100 * float((Z == U[ix]).all(1).mean())
        o[k] = dict(kept=len(ix), ours=f(V), verified=100 * float(ok.mean()), complete=whole, ctr=f(ctr(A[ix])), cbc=f(cbc(B[ix], True)))
    out[nm] = o; print(nm, o)
# merge of two encrypted scenes: each splat is accepted by exactly one scene key
a, b = io.load('Guitar'), io.load('Biker'); Ca, Ta, Ha = S.encrypt(a, K, NONCE); Cb, Tb, Hb = S.encrypt(b, K, bytes(16)); M = np.vstack([Ca, Cb]); Tm = np.vstack([Ta, Tb])
va, oka, _ = S.decrypt(M, Ha, S.user_key(K, Ha, 2), Tm); vb, okb, _ = S.decrypt(M, Hb, S.user_key(K, Hb, 2), Tm)
out['merge'] = dict(na=len(a), nb=len(b), acca=int(oka.sum()), accb=int(okb.sum()), both=int((oka & okb).sum()), exact=bool((va[oka] == a).all() and (vb[okb] == b).all())); print(out['merge'])
save('order', out)
