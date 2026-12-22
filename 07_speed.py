"""Median time of 5 runs: SplatSeal with 1, 2, 4 threads and standard ciphers on the same data. Run on an idle machine."""
import time, platform; from common import *; from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes; from cryptography.hazmat.primitives.ciphers.aead import AESGCM
def med(f, k=5):
    t = []
    for _ in range(k): a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return float(np.median(t))
out = dict(cpu=[l.split(':')[1].strip() for l in open('/proc/cpuinfo') if 'model name' in l][0], python=platform.python_version())
for nm in NAMES:
    U = io.load(nm); n, d = U.shape; C, T, H = S.encrypt(U, K, NONCE); top = 3 if d > 14 else 2; o = dict(mb=U.nbytes / 1e6, n=n); uk = S.user_key(K, H, top)
    for th in (1, 2, 4): o['enc%d' % th] = med(lambda: S.encrypt(U, K, NONCE, threads=th)); o['dec%d' % th] = med(lambda: S.decrypt(C, H, uk, T, threads=th))
    o['dec_l1'] = med(lambda: S.decrypt(C, H, S.user_key(K, H, 1), T)); b = U.tobytes()
    o['ctr'] = med(lambda: Cipher(algorithms.AES(K), modes.CTR(NONCE)).encryptor().update(b)); o['cbc'] = med(lambda: Cipher(algorithms.AES(K), modes.CBC(NONCE)).encryptor().update(b[:len(b) // 16 * 16])); o['chacha'] = med(lambda: Cipher(algorithms.ChaCha20(K, NONCE), None).encryptor().update(b))
    g = AESGCM(K); m = 4 * d; q = min(n, 50000); o['gcm_splat'] = med(lambda: [g.encrypt(i.to_bytes(12, 'little'), b[i * m:i * m + m], None) for i in range(q)], 3) * n / q
    out[nm] = o; print(nm, {k: round(v, 3) for k, v in o.items()})
save('speed', out)
