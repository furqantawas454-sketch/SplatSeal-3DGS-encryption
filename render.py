"""Small CPU renderer for 3D Gaussian splatting (EWA projection, front-to-back blending, SH degree 0-3)."""
import numpy as np, numba as nb
def look(eye, target, up, W, H, fov):
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up)); z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
    return dict(R=np.stack([x, y, z]), eye=eye, f=.5 * H / np.tan(np.radians(fov) / 2), W=W, H=H)
def sh_basis(d, k):
    x, y, z = d.T; b = [-.4886025 * y, .4886025 * z, -.4886025 * x]
    if k > 3: b += [1.0925485 * x * y, -1.0925485 * y * z, .3153916 * (3 * z * z - 1), -1.0925485 * x * z, .5462742 * (x * x - y * y)]
    if k > 8: b += [-.5900436 * y * (3 * x * x - y * y), 2.8906114 * x * y * z, -.4570458 * y * (5 * z * z - 1), .3731764 * z * (5 * z * z - 3),
                    -.4570458 * x * (5 * z * z - 1), 1.4453057 * z * (x * x - y * y), -.5900436 * x * (x * x - 3 * y * y)]
    return np.stack(b, 1)
@nb.njit(parallel=True, cache=True)
def _blend(u, v, a, b, c, rx, ry, col, al, W, H, bg):
    im = np.zeros((H, W, 3), np.float32); T = np.ones((H, W), np.float32); B = 32
    for t in nb.prange(B):
        y0, y1 = t * H // B, (t + 1) * H // B; left = (y1 - y0) * W
        for i in range(len(u)):
            ya, yb = max(y0, int(np.ceil(v[i] - ry[i]))), min(y1 - 1, int(v[i] + ry[i]))
            if ya > yb: continue
            xa, xb = max(0, int(np.ceil(u[i] - rx[i]))), min(W - 1, int(u[i] + rx[i]))
            for y in range(ya, yb + 1):
                dy = y - v[i]
                for x in range(xa, xb + 1):
                    if T[y, x] < .004: continue
                    dx = x - u[i]; e = a[i] * dx * dx + 2 * b[i] * dx * dy + c[i] * dy * dy
                    if e > 9: continue
                    w = al[i] * np.exp(-.5 * e); q = T[y, x] * w
                    for k in range(3): im[y, x, k] += q * col[i, k]
                    T[y, x] *= 1 - w
                    if T[y, x] < .004: left -= 1
            if left <= 0: break
    for y in nb.prange(H):
        for x in range(W):
            for k in range(3): im[y, x, k] += T[y, x] * bg
    return im
def project(F, cam, near=.05):
    """Visible splats, nearest first: row numbers, values, opacity, screen centre u v, depth, screen covariance S and its determinant D, rotation, scales."""
    F = F.astype(np.float64); R, f, W, H = cam['R'], cam['f'], cam['W'], cam['H']
    p = (F[:, :3] - cam['eye']) @ R.T; al = 1 / (1 + np.exp(-F[:, 10])); s = np.exp(np.clip(F[:, 3:6], -30, 30))
    with np.errstate(all='ignore'):
        z = p[:, 2]; u = f * p[:, 0] / z + W / 2; v = f * p[:, 1] / z + H / 2; r = 3 * f * s.max(1) / z
        k = np.flatnonzero((z > near) & (al > .004) & (u + r > 0) & (u - r < W) & (v + r > 0) & (v - r < H) & (np.abs(u) + np.abs(v) < 1e5))
    k = k[np.argsort(z[k], kind='stable')]; F, p, al, s, u, v, z = F[k], p[k], al[k], s[k], u[k], v[k], z[k]
    q = F[:, 6:10]; q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12); w, x, y, t = q.T
    M = np.stack([1-2*(y*y+t*t), 2*(x*y-w*t), 2*(x*t+w*y), 2*(x*y+w*t), 1-2*(x*x+t*t), 2*(y*t-w*x), 2*(x*t-w*y), 2*(y*t+w*x), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
    J = np.zeros((len(k), 2, 3)); J[:, 0, 0] = J[:, 1, 1] = f / z; J[:, 0, 2] = -f * p[:, 0] / z**2; J[:, 1, 2] = -f * p[:, 1] / z**2
    A = np.einsum('nij,jk->nik', J, R) @ M * s[:, None, :]; S = A @ A.transpose(0, 2, 1); S[:, 0, 0] += .3; S[:, 1, 1] += .3
    D = S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1]**2; D = np.maximum(D, 1e-9)
    return k, F, al, u, v, z, S, D, M, s
def render(F, cam, bg=1.0, grey=False):
    """F: (n,d) float32 in SplatSeal column order; only 11 columns = geometry only (grey: brightness from depth and surface direction)."""
    k, F, al, u, v, z, S, D, M, s = project(F, cam); R, W, H = cam['R'], cam['W'], cam['H']
    if F.shape[1] < 14 or grey:
        n = np.take_along_axis(M, s.argmin(1)[:, None, None].repeat(3, 1), 2)[:, :, 0]; c0, c1 = np.percentile(np.log(z), (2, 98)); near01 = 1 - np.clip((np.log(z) - c0) / max(c1 - c0, 1e-9), 0, 1)   # nearer = brighter
        col = np.repeat((.08 + .72 * near01 + .2 * np.abs(n @ R[2]))[:, None], 3, 1)
    else:
        col = .5 + .28209479 * F[:, 11:14]
        if F.shape[1] > 14:
            d = F[:, :3] - cam['eye']; d /= np.linalg.norm(d, axis=1, keepdims=True); m = (F.shape[1] - 14) // 3
            col = col + np.einsum('nck,nk->nc', F[:, 14:].reshape(-1, 3, m), sh_basis(d, m))
        col = np.maximum(col, 0)
    return np.clip(_blend(u, v, S[:, 1, 1] / D, -S[:, 0, 1] / D, S[:, 0, 0] / D, 3 * np.sqrt(S[:, 0, 0]), 3 * np.sqrt(S[:, 1, 1]), col.astype(np.float32), al.astype(np.float32), W, H, bg), 0, 1)
