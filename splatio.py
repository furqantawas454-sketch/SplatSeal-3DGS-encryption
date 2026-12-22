"""Readers and writer for 3DGS files: PLY (standard), SPLAT (32 bytes) and SPZ v2. All return (n,d) uint32 patterns."""
import gzip, json, os
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__)); DATA = os.environ.get('SPLAT_DATA', os.path.join(ROOT, 'data'))
G = ['x', 'y', 'z', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3', 'opacity']
def names(d): return G + ['f_dc_0', 'f_dc_1', 'f_dc_2'] + ['f_rest_%d' % i for i in range(d - 14)]
FIRST = [0, 3, 6, 10, 11, 14]                       # first column of each attribute group
def spread(v, d, t): return np.repeat(np.array(v, t), np.diff(FIRST[:len(v)] + [d]))
def F(U): return U.view(np.float32)
def pack(cols): return np.ascontiguousarray(np.hstack([np.asarray(c, np.float32) for c in cols])).view(np.uint32)
def logit(a): a = np.clip(a, 1 / 512, 1 - 1 / 512); return np.log(a / (1 - a))
def read_ply(p, extra=False):
    b = open(p, 'rb').read(); e = b.index(b'end_header\n') + 11; h = b[:e].decode().split('\n')
    n = [int(l.split()[2]) for l in h if l.startswith('element vertex')][0]
    props = [l.split()[2] for l in h if l.startswith('property float ')]
    A = np.frombuffer(b, '<u4', n * len(props), e).reshape(n, len(props)); ix = {q: i for i, q in enumerate(props)}
    d = 14 + sum(q.startswith('f_rest') for q in props)
    U = np.ascontiguousarray(A[:, [ix[q] for q in names(d)]])
    if not extra: return U
    tags = np.ascontiguousarray(A[:, [ix[q] for q in ('nx', 'ny', 'nz')]]) if 'nx' in ix else None
    hdr = [l[18:] for l in h if l.startswith('comment splatseal ')]
    if hdr:
        j = json.loads(hdr[0]); hdr = dict(nonce=bytes.fromhex(j['nonce']), tag=bytes.fromhex(j['tag']), n=j['n'], lo=spread(j['lo'], d, np.uint32), R=spread(j['R'], d, np.uint64))
    return U, tags, hdr or None
def write_ply(p, U, tags=None, hdr=None):
    n, d = U.shape; nm = names(d); order = ['x', 'y', 'z', 'nx', 'ny', 'nz'] + nm[11:] + ['opacity'] + nm[3:10]
    col = {q: U[:, i] for i, q in enumerate(nm)}
    for i, q in enumerate(('nx', 'ny', 'nz')): col[q] = np.zeros(n, np.uint32) if tags is None else tags[:, i]
    c = '' if hdr is None else 'comment splatseal ' + json.dumps(dict(nonce=hdr['nonce'].hex(), tag=hdr['tag'].hex(), n=hdr['n'], lo=hdr['lo'][FIRST[:5 + (d > 14)]].tolist(), R=hdr['R'][FIRST[:5 + (d > 14)]].tolist())) + '\n'
    head = 'ply\nformat binary_little_endian 1.0\n%selement vertex %d\n' % (c, n) + ''.join('property float %s\n' % q for q in order) + 'end_header\n'
    with open(p, 'wb') as f: f.write(head.encode()); f.write(np.stack([col[q] for q in order], 1).astype('<u4').tobytes())
def read_splat(p):
    r = np.fromfile(p, np.dtype([('p', '<f4', 3), ('s', '<f4', 3), ('c', 'u1', 4), ('q', 'u1', 4)]))
    c = r['c'] / 255.0
    return pack([r['p'], np.log(np.maximum(r['s'], 1e-9)), (r['q'].astype(float) - 128) / 128, logit(c[:, 3:]), (c[:, :3] - .5) / 0.28209479])
def read_spz(p):
    b = gzip.open(p).read(); h = np.frombuffer(b[:12], '<u4'); n = int(h[2]); m = {0: 0, 1: 3, 2: 8, 3: 15}[b[12]]; fb = b[13]; o = 16
    assert h[1] == 2
    def take(k):
        nonlocal o; a = np.frombuffer(b, np.uint8, n * k, o).reshape(n, k); o += n * k; return a.astype(np.int32)
    q = take(9).reshape(n, 3, 3); v = q[..., 0] | q[..., 1] << 8 | q[..., 2] << 16; v = np.where(v >= 1 << 23, v - (1 << 24), v)
    op = logit(take(1) / 255); dc = (take(3) / 255 - .5) / .15; sc = take(3) / 16 - 10; r = take(3) / 127.5 - 1
    w = np.sqrt(np.maximum(0, 1 - (r ** 2).sum(1, keepdims=True))); sh = (take(3 * m) - 128) / 128
    sh = sh.reshape(n, m, 3).transpose(0, 2, 1).reshape(n, -1)      # PLY order: all red, all green, all blue
    return pack([v / 2.0 ** fb, sc, w, r, op, dc, sh])
SCENES = dict(Skull='gs_Skull.splat', Guitar='guitar.ply', Biker='biker.ply', Lizard='hornedlizard.spz', Racoon='racoonfamily.spz')
def load(name):
    p = os.path.join(DATA, SCENES[name]); return {'ply': read_ply, 'splat': read_splat, 'spz': read_spz}[p.rsplit('.', 1)[1]](p)
