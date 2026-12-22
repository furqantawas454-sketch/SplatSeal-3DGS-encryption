"""Splat tags and set tag: tampering tests, truncated-tag check, and picture quality after damage."""
from common import *
rng = np.random.default_rng(9); out = {}
for nm in ('Biker', 'Lizard'):
    U = io.load(nm); n, d = U.shape; C, T, H = S.encrypt(U, K, NONCE); top = 3 if d > 14 else 2; uk = S.user_key(K, H, top); o = {}
    def test(k, C2, T2, bad, H2=H):
        V, ok, whole = S.decrypt(C2, H2, uk, T2); o[k] = dict(changed=int(bad.sum()), rejected=int((~ok & bad).sum()), false_reject=int((~ok & ~bad).sum()), complete=whole)
    al = np.ones(n, bool); r = np.arange(n); no = ~al
    C2 = C.copy(); C2[r, rng.integers(0, d, n)] ^= np.uint32(1) << rng.integers(0, 32, n).astype(np.uint32); test('one bit flipped in every splat', C2, T, al)
    T2 = T.copy(); T2[r, rng.integers(0, 3, n)] ^= np.uint32(1) << rng.integers(0, 30, n).astype(np.uint32); test('one bit flipped in every tag', C, T2, al)
    p = np.roll(r, 1); test('tags moved to other splats', C, T[p], al)
    C2 = C.copy(); C2[:, 11:14] = C[p, 11:14]; test('base colour copied from another splat', C2, T, al)
    Cn, Tn, Hn = S.encrypt(U, K, bytes(16)); test('splats from an older encryption (other nonce)', Cn, Tn, al)
    test('one splat deleted', C[1:], T[1:], no[1:]); test('one splat duplicated', np.vstack([C, C[:1]]), np.vstack([T, T[:1]]), np.append(no, False))
    H2 = dict(H); H2['n'] = n - 1; test('count in header lowered and one splat deleted', C[1:], T[1:], no[1:], H2)
    # truncated tags: how often a random tag is accepted
    tg = S.Tagger(S.scene_keys(K, NONCE, H['lo'], H['R'])[1], d)
    tt = np.vstack([tg(np.random.default_rng(100 + i).integers(0, 2**20, (200000, d), dtype=np.uint32))[0] for i in range(5)]); g = rng.integers(0, 1 << 30, len(tt), dtype=np.uint32)
    o['trunc'] = {b: int((((tt[:, 0] ^ g) & ((1 << b) - 1)) == 0).sum()) for b in (4, 6, 8, 10, 12, 14)}; o['trials'] = len(tt)
    cm = [cam(nm, F(U), 45 * v) for v in range(4)]; ref = [show(U, c) for c in cm]; o['damage'] = {}; pics = {}
    for s in (.0001, .001, .01, .05, .1, .3, .5):
        hit = rng.random(n) < s; C2 = C.copy(); i = np.flatnonzero(hit); C2[i, rng.integers(0, d, len(i))] ^= np.uint32(1) << rng.integers(0, 32, len(i)).astype(np.uint32)
        V, ok, _ = S.decrypt(C2, H, uk, T); a = [show(V[ok], c) for c in cm]; b = [show(V, c) for c in cm]
        o['damage'][s] = dict(dropped=100 * float((~ok).mean()), psnr=np.mean([psnr(x, y) for x, y in zip(ref, a)]), ssim=np.mean([ssim(x, y) for x, y in zip(ref, a)]), psnr_nocheck=np.mean([psnr(x, y) for x, y in zip(ref, b)]), ssim_nocheck=np.mean([ssim(x, y) for x, y in zip(ref, b)]))
        if s in (.01, .1, .5): pics['drop%g' % s] = a[0]; pics['raw%g' % s] = b[0]
    np.savez_compressed(os.path.join(RES, 'damage_%s.npz' % nm), ref=(ref[0] * 255).astype(np.uint8), **{k: (v * 255).astype(np.uint8) for k, v in pics.items()}); out[nm] = o; print(nm, json.dumps(o, default=float))
save('tags', out)
