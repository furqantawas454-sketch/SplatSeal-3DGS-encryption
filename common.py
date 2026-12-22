import json, os, numpy as np, splatseal as S, splatio as io, render as Rn
ROOT = io.ROOT; RES = os.path.join(ROOT, 'results'); FIG = os.path.join(ROOT, 'figures'); os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
K = bytes(range(32)); NONCE = bytes(range(100, 116)); NAMES = list(io.SCENES); F = io.F
# camera per scene: direction, up vector, distance, field of view, upward shift (distance and shift in units of the scene radius)
CAM = dict(Skull=((.45, -.25, 1), (0, -1, 0), 4.0, 45, .42), Guitar=((1, -.1, .25), (0, -1, 0), 7.5, 45, 1.0), Biker=((-1, -.1, .35), (0, -1, 0), 3.6, 45, 0),
           Lizard=((.6, .5, .6), (0, 1, 0), 2.1, 50, 0), Racoon=((.25, .12, 1), (0, 1, 0), 2.1, 50, .17))
def save(name, obj):
    json.dump(obj, open(os.path.join(RES, name + '.json'), 'w'), indent=1, default=lambda o: o.tolist())
def res(name): return json.load(open(os.path.join(RES, name + '.json')))
def cam(name, X, turn=0, size=480):
    d, up, dist, fov, shift = CAM[name]; c = np.median(X[:, :3], 0); s = np.median(np.linalg.norm(X[:, :3] - c, axis=1)); c = c + shift * s * np.array(up, float); t = np.radians(turn); d = np.array(d, float)
    d = np.array([np.cos(t) * d[0] + np.sin(t) * d[2], d[1], -np.sin(t) * d[0] + np.cos(t) * d[2]])
    return Rn.look(c + d / np.linalg.norm(d) * s * dist, c, up, size, size, fov)
def show(U, cm, **k): return Rn.render(F(np.ascontiguousarray(U)), cm, **k)
def psnr(a, b): m = ((a - b)**2).mean(); return float('inf') if m == 0 else 10 * np.log10(1 / m)
def ssim(a, b):
    from skimage.metrics import structural_similarity as f; return f(a, b, channel_axis=2, data_range=1.0)
def bits8(U, hdr):
    """position of each value inside its public range, as 0..255"""
    return ((S.to_ord(U) - hdr['lo']).astype(np.uint64) * 256 // hdr['R'][:U.shape[1]]).astype(np.uint8)
