"""Encrypted PLY files through independent software: plyfile and PlayCanvas splat-transform. SPLAT_TOOLS = name=path list, see README."""
import subprocess, tempfile; from common import *; from plyfile import PlyData
TOOLS = dict(x.split('=') for x in os.environ['SPLAT_TOOLS'].split(',')); out = {}      # e.g. v2=/path/splat-transform,v3=/path/...
def run(a, *act, tool=None):
    b = a[:-4] + '_o.ply'; r = subprocess.run(['node', tool or list(TOOLS.values())[0], '-w', a, *act, b], capture_output=True, text=True); return b, r
for nm in NAMES:
    U = io.load(nm); n, d = U.shape; C, T, H = S.encrypt(U, K, NONCE); top = 3 if d > 14 else 2; uk = S.user_key(K, H, top); o = {}
    with tempfile.TemporaryDirectory() as t:
        e = t + '/enc.ply'; io.write_ply(e, C, T, H); p = t + '/plain.ply'; io.write_ply(p, U); o['size_plain'], o['size_enc'] = os.path.getsize(p), os.path.getsize(e)
        o['plyfile'] = len(PlyData.read(e)['vertex'].data); C1, T1, H1 = io.read_ply(e, True); V, ok, w = S.decrypt(C1, H1, uk, T1); o['file_roundtrip'] = bool((V == U).all() and w)
        ref = np.sort(np.ascontiguousarray(U).view('V%d' % (4 * d)).ravel())
        o['same_columns'] = {}
        for ver, tl in TOOLS.items():            # does the tool itself keep plain values bit-exact?
            A = io.read_ply(p); B = io.read_ply(run(p, tool=tl)[0]); o['same_columns'][ver] = [q for i, q in enumerate(io.names(d)) if (A[:, i] != B[:, i]).any()]
        for k, a in {(v, q): (tl, w) for v, tl in TOOLS.items() for q, w in {'copy': [], 'morton': ['-m'], 'filter-nan': ['-N'], 'box': ['-B', '0,-,-,-,-,-']}.items()}.items():
            b, r = run(e, *a[1], tool=a[0]); k = ' '.join(k)
            try:
                C2, T2, h2 = io.read_ply(b, True); V, ok, w = S.decrypt(C2, H, uk, T2); o[k] = dict(kept=len(C2), accepted=int(ok.sum()), exact=int(np.isin(np.ascontiguousarray(V[ok]).view('V%d' % (4 * d)).ravel(), ref).sum()), complete=w, header_kept=h2 is not None)
            except Exception as x: o[k] = repr(x)[:200] + r.stderr[-300:] + r.stdout[-300:]
        x = np.frombuffer(np.random.default_rng(0).bytes(U.nbytes), np.uint32).reshape(U.shape); q = t + '/raw.ply'; io.write_ply(q, x); b, r = run(q, '-N')
        try: o['raw_after_filter_nan'] = len(io.read_ply(b))
        except Exception as z: o['raw_after_filter_nan'] = repr(z)[:100] + r.stderr[-200:]
    out[nm] = o; print(nm, json.dumps(o))
save('tools', out)
