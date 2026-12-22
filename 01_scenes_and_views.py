"""Table 'scenes', renders at each access level, PSNR/SSIM over 8 views. usage: 01_... SCENE"""
import sys; from common import *
nm = sys.argv[1]; U = io.load(nm); n, d = U.shape; C, T, H = S.encrypt(U, K, NONCE); top = 3 if d > 14 else 2
D = {l: S.decrypt(C, H, S.user_key(K, H, l), T) for l in range(1, top + 1)}
o = dict(n=n, d=d, mb=n * d * 4 / 1e6, ply_mb=n * (d + 3) * 4 / 1e6, exact=bool((D[top][0] == U).all()), valid=bool(D[top][1].all()), whole=D[top][2],
         finite=bool(np.isfinite(F(C)).all()), dup=n - len(np.unique(U, axis=0)), dupgeo=n - len(np.unique(U[:, :11], axis=0)), bits=[float(np.log2(H['R'].astype(float))[s].sum()) for _, s in S.level_slices(d)],
         half=[[float(np.log2(H['R'].astype(float))[s][:S.split(s.stop - s.start)].sum()), float(np.log2(H['R'].astype(float))[s][S.split(s.stop - s.start):].sum())] for _, s in S.level_slices(d)])
np.random.seed(0); wrong = S.decrypt(C, H, (top, S.scene_keys(bytes([K[0] ^ 1]) + K[1:], NONCE, H['lo'], H['R'])[top]))[0]
ims = {}; q = {k: [] for k in ('enc', 'wrong', 'l1', 'l2', 'full')}
for v in range(8):
    cm = cam(nm, F(U), 45 * v); a = show(U, cm)
    b = dict(enc=show(C, cm), wrong=show(wrong, cm), l1=show(D[1][0], cm), l2=show(D[2][0], cm), full=show(D[top][0], cm))
    for k in b: q[k].append((psnr(a, b[k]), ssim(a, b[k])))
    if v == 0: ims = dict(plain=a, **b)
o['quality'] = {k: dict(psnr=float(np.mean([x[0] for x in v])), ssim=float(np.mean([x[1] for x in v]))) for k, v in q.items()}
np.savez_compressed(os.path.join(RES, 'views_%s.npz' % nm), **{k: (v * 255).round().astype(np.uint8) for k, v in ims.items()}); save('scene_' + nm, o); print(nm, o)
