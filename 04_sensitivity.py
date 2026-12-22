"""Plaintext, key and nonce sensitivity. usage: 04_... SCENE (key test: first 20,000 splats, all 256 bits)"""
import sys; from common import *
nm = sys.argv[1]; U = io.load(nm); n, d = U.shape; C, T, H = S.encrypt(U, K, NONCE); R = H['R']; lo = H['lo']; L = S.level_slices(d); k = S.scene_keys(K, NONCE, lo, R)
def core(O, key=k):
    X = O - lo; Y = np.empty_like(X)
    for l, s in L:
        x = np.ascontiguousarray(X[:, s]); S.Level(key[l], l, s.stop - s.start, s.start).run(x, R[s], Y[:, :s.start]); Y[:, s] = x
    return Y
def diff(a, b, sl=slice(None)):
    a, b = a[:, sl].astype(float), b[:, sl].astype(float); return 100 * float((a != b).mean()), 100 * float((np.abs(a - b) / R[sl]).mean())
m = min(n, 60000); O = S.to_ord(U[:m]); base = core(O); o = {'m': m, 'plain': {}}
for l, s in L:                                   # smallest possible change of one value in level l
    j = np.random.default_rng(l).integers(s.start, s.stop, m); O2 = O.copy(); r = np.arange(m); up = O2[r, j] - lo[j] + 1 < R[j]; O2[r, j] = np.where(up, O2[r, j] + 1, O2[r, j] - 1); Y = core(O2)
    o['plain']['L%d' % l] = {'L%d' % a: diff(base, Y, b) for a, b in L}; o['plain']['L%d' % l]['worst'] = 100 * float((base[:, s.start:] != Y[:, s.start:]).mean(1).min())
if nm in ('Biker', 'Lizard'):
    q = 20000; O = O[:q]; base = base[:q]; ks = []; wrong = []
    for b in range(256):
        K2 = bytearray(K); K2[b // 8] ^= 1 << b % 8; k2 = S.scene_keys(bytes(K2), NONCE, lo, R); ks.append(diff(base, core(O, k2)))
        V, ok, _ = S.decrypt(C[:q], H, (3, k2[3]) if d > 14 else (2, k2[2]), T[:q]); wrong.append((*diff(O, S.to_ord(V)), float(ok.mean())))
    nn = []
    for b in range(128):
        N2 = bytearray(NONCE); N2[b // 8] ^= 1 << b % 8; nn.append(diff(base, core(O, S.scene_keys(K, bytes(N2), lo, R))))
    o.update(key=ks, wrong=wrong, nonce=nn)
save('sens_' + nm, o); print(nm, o['plain'], [np.array(o[x]).mean(0).tolist() + np.array(o[x]).min(0).tolist() for x in ('key', 'wrong', 'nonce') if x in o])
