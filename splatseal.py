"""SplatSeal: order-free, range-preserving, three-level encryption of 3D Gaussian splatting scenes.

A scene is a uint32 array of shape (n, d). Row = one splat, columns = the float32 bit patterns in this order:
  level 1 (geometry)     x y z scale_0 scale_1 | scale_2 rot_0..3 opacity
  level 2 (base colour)  f_dc_0 | f_dc_1 f_dc_2
  level 3 (view colour)  f_rest_0 ... f_rest_{m-1}   (absent when m = 0)
"""
import hashlib, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import numba as nb
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

ROUNDS = 4
CHUNK = 1 << 14
STEP = 1 << 20                       # range limits are rounded outwards to multiples of 2^20 ordinals
OMIN, OMAX = 0x00800000, 0xFF7FFFFF   # ordinals of the most negative and the largest finite float32
TAG_BASE, TAG_MOD = 0x80000000, 1 << 30   # tags are stored as floats in [0, 2)

# ---------- float32 <-> ordered integer ----------
def to_ord(u):
    u = u.astype(np.uint32, copy=False)
    return np.where(u >> 31, np.uint32(0xFFFFFFFF) - u, u | np.uint32(0x80000000)).astype(np.uint32)

def from_ord(o):
    o = o.astype(np.uint32, copy=False)
    return np.where(o >> 31, o & np.uint32(0x7FFFFFFF), np.uint32(0xFFFFFFFF) - o).astype(np.uint32)

GROUPS = [((0, 3), True), ((3, 6), False), ((6, 10), True), ((10, 11), False), ((11, 14), True), ((14, None), True)]
#          position          scale            rotation         opacity           base colour       view colour
def public_range(o):
    """one public range per attribute group; symmetric about zero for signed attributes, so that
    neither the aspect ratio of the scene nor per-axis limits are shown"""
    n, d = o.shape; lo = np.empty(d, np.int64); hi = np.empty(d, np.int64); a = o.min(0).astype(np.int64); b = o.max(0).astype(np.int64)
    if a.min() < OMIN or b.max() > OMAX: raise ValueError('scene contains NaN or infinite values')
    for (i, j), sym in GROUPS:
        if i >= d: continue
        l, h = a[i:j].min(), b[i:j].max()
        if sym: h = max(h, 0xFFFFFFFF - l); l = 0xFFFFFFFF - h
        h = min((h // STEP + 1) * STEP - 1, OMAX); lo[i:j] = 0xFFFFFFFF - h if sym else max(l // STEP * STEP, OMIN); hi[i:j] = h
    return lo.astype(np.uint32), (hi - lo + 1).astype(np.uint64)

# ---------- keys ----------
def shake(n, *parts):
    h = hashlib.shake_256()
    for p in parts: h.update(len(p).to_bytes(4, 'little') + p)
    return h.digest(n)

def scene_keys(K, nonce, lo, R):
    """level keys k[1..3] (k[l-1] is one-way from k[l]) for one scene"""
    k = {3: shake(32, b'scene', K, nonce, lo.tobytes(), R.tobytes())}
    for l in (2, 1): k[l] = shake(32, b'down', k[l + 1])
    return k

# ---------- keyed function: NH hash (4 x 64 bit) followed by AES-256 ----------
@nb.njit(nogil=True, cache=True)
def nh(M, K, H):
    n, w = M.shape
    for i in range(n):
        for t in range(4):
            s = np.uint64(0)
            for j in range(0, w, 2):
                a = np.uint32(M[i, j] + K[j + 2 * t]); b = np.uint32(M[i, j + 1] + K[j + 1 + 2 * t])
                s += np.uint64(a) * np.uint64(b)
            H[i, t] = s

class PRF:
    def __init__(self, key, label, width):
        self.w = width + width % 2
        self.K = np.frombuffer(shake(4 * (self.w + 6), key, label, b'nh'), np.uint32)
        self.a, self.b = (algorithms.AES(shake(32, key, label, x)) for x in (b'aes1', b'aes2'))
    def __call__(self, M, blocks):
        n = len(M)
        if M.shape[1] < self.w: M = np.hstack([M, np.zeros((n, self.w - M.shape[1]), np.uint32)])
        H = np.empty((n, 4), np.uint64); nh(np.ascontiguousarray(M), self.K, H)
        y = np.frombuffer(Cipher(self.a, modes.ECB()).encryptor().update(H[:, :2].tobytes()), np.uint64).reshape(n, 2) ^ H[:, 2:]
        B = np.repeat(y[:, None, :], blocks, 1); B[:, :, 0] ^= np.arange(blocks, dtype=np.uint64)
        return np.frombuffer(Cipher(self.b, modes.ECB()).encryptor().update(B.tobytes()), np.uint64).reshape(n, blocks, 2)

@nb.njit(nogil=True, cache=True)
def add_mod(X, a, W, R, sign):
    """X[:, a+j] = X[:, a+j] +- (128-bit word W[:, j]) mod R[a+j]"""
    n, h, _ = W.shape
    for j in range(h):
        r = R[a + j]; c = (np.uint64(0xFFFFFFFFFFFFFFFF) % r + np.uint64(1)) % r
        for i in range(n):
            k = ((W[i, j, 1] % r) * c + W[i, j, 0] % r) % r
            x = np.uint64(X[i, a + j])
            X[i, a + j] = np.uint32((x + k) % r if sign > 0 else (x + r - k) % r)

# ---------- one level = tweaked four-round Feistel network on one wide block ----------
def split(d): return d // 2
class Level:
    def __init__(self, key, l, d, t, rounds=ROUNDS):
        self.h, self.d, self.rounds = split(d), d, rounds
        self.f = [PRF(key, b'L%d R%d' % (l, r), t + (self.h if r % 2 == 0 else d - self.h)) for r in range(rounds)]
    def run(self, X, R, T, inverse=False):
        h, d = self.h, self.d
        for r in (reversed(range(self.rounds)) if inverse else range(self.rounds)):
            src, a, m = (X[:, :h], h, d - h) if r % 2 == 0 else (X[:, h:], 0, h)
            add_mod(X, a, self.f[r](np.hstack([T, src]), m), R, -1 if inverse else 1)

def level_slices(d):
    s = [(1, slice(0, 11)), (2, slice(11, 14))]
    if d > 14: s.append((3, slice(14, d)))
    return s

def _chunks(n): return [slice(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]
def _map(f, n, threads):
    if threads == 1: return [f(c) for c in _chunks(n)]
    with ThreadPoolExecutor(threads) as ex: return list(ex.map(f, _chunks(n)))

class Tagger:
    def __init__(self, k1, d): self.f = PRF(k1, b'tag', d); self.k = k1
    def __call__(self, C):
        w = self.f(C, 4)                       # 512 bits: 256 for the splat tag, 256 for the set tag
        t = np.stack([w[:, 0, 0], w[:, 0, 1], w[:, 1, 0]], 1) % np.uint64(TAG_MOD)
        return (t + np.uint64(TAG_BASE)).astype(np.uint32), w[:, 2:].reshape(-1, 4)
def _sum256(W):
    """sum of 256-bit numbers modulo 2^256"""
    s = 0
    for j in range(4):
        lo = int((W[:, j] & np.uint64(0xFFFFFFFF)).sum()); hi = int((W[:, j] >> np.uint64(32)).sum())
        s += (lo + (hi << 32)) << (64 * j)
    return s
def _set_tag(k1, total, n): return shake(16, k1, b'set', (total % (1 << 256)).to_bytes(32, 'little'), n.to_bytes(8, 'little'))

def encrypt(U, K, nonce=None, threads=4, rounds=ROUNDS):
    """U: (n,d) uint32 float patterns. Returns cipher patterns, splat tags (n,3), public header."""
    nonce = os.urandom(16) if nonce is None else nonce
    n, d = U.shape; O = to_ord(U); lo, R = public_range(O); k = scene_keys(K, nonce, lo, R)
    L = [(Level(k[l], l, s.stop - s.start, s.start, rounds), s) for l, s in level_slices(d)]; tg = Tagger(k[1], d)
    C = np.empty_like(O); tags = np.empty((n, 3), np.uint32)
    def job(c):
        X = O[c] - lo; Y = np.empty_like(X)
        for lev, s in L:
            x = np.ascontiguousarray(X[:, s]); lev.run(x, R[s], Y[:, :s.start]); Y[:, s] = x
        t, w = tg(Y); C[c] = from_ord(Y + lo); tags[c] = t
        return _sum256(w)
    total = sum(_map(job, n, threads))
    return C, tags, dict(nonce=nonce, lo=lo, R=R, n=n, tag=_set_tag(k[1], total, n))

def user_key(K, hdr, level): return level, scene_keys(K, hdr['nonce'], hdr['lo'], hdr['R'])[level]

def decrypt(C, hdr, ukey, tags=None, threads=4, rounds=ROUNDS):
    """ukey = (level, key). Returns patterns of the opened levels, per-splat validity and the set check."""
    level, key = ukey; k = {level: key}
    for l in range(level - 1, 0, -1): k[l] = shake(32, b'down', k[l + 1])
    n, d = C.shape; lo, R = hdr['lo'], hdr['R']; sl = [(l, s) for l, s in level_slices(d) if l <= level]; end = sl[-1][1].stop
    L = [(Level(k[l], l, s.stop - s.start, s.start, rounds), s) for l, s in sl]; tg = Tagger(k[1], d)
    U = np.empty((n, end), np.uint32); ok = np.ones(n, bool)
    def job(c):
        Y = to_ord(C[c]) - lo; total = 0
        inr = (Y < R).all(1); Y = np.where(inr[:, None], Y, 0).astype(np.uint32)
        if tags is not None:
            t, w = tg(Y); good = inr & (t == tags[c]).all(1); ok[c] = good; total = _sum256(w)
        for lev, s in L:
            x = np.ascontiguousarray(Y[:, s]); lev.run(x, R[s], Y[:, :s.start], True); U[c, s] = from_ord(x + lo[s])
        return total
    total = sum(_map(job, n, threads))
    whole = None if tags is None else bool(ok.all()) and n == hdr['n'] and _set_tag(k[1], total, n) == hdr['tag']
    return U, ok, whole
