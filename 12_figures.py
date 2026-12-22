"""All data figures (vector PDF + 600 dpi PNG)."""
from common import *; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
import glob, matplotlib.font_manager as fm
for p in glob.glob('/usr/share/**/texgyrepagella-*.otf', recursive=True): fm.fontManager.addfont(p)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['TeX Gyre Pagella', 'Palatino', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': .6, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
B, O, G, P, Y, GR = '#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#666666'
def out(f, n): f.savefig(os.path.join(FIG, n + '.pdf'), bbox_inches='tight', pad_inches=.02, dpi=300); f.savefig(os.path.join(FIG, n + '.png'), bbox_inches='tight', pad_inches=.02, dpi=600); plt.close(f)
ZOOM = (231, 122, 60)      # part of the Racoon picture enlarged in the anatomy figure: left, top, size in pixels
def views():
    cols = ['plain', 'enc', 'wrong', 'l1', 'l2', 'full']; tt = ['Original', 'No key', 'Wrong key', 'Level 1 key', 'Level 2 key', 'Top key']
    f, ax = plt.subplots(5, 6, figsize=(7.1, 6.0)); f.subplots_adjust(wspace=.03, hspace=.03)
    for i, nm in enumerate(NAMES):
        z = np.load(os.path.join(RES, 'views_%s.npz' % nm))
        for j, c in enumerate(cols):
            a = ax[i, j]; a.imshow(z[c], interpolation='lanczos'); a.set_xticks([]); a.set_yticks([]); [s.set(visible=True, linewidth=.4, color='#999999') for s in a.spines.values()]
            if i == 0: a.set_title(tt[j])
            if j == 0: a.set_ylabel(nm)
    out(f, 'fig_views')
def orbit():
    f, ax = plt.subplots(4, 8, figsize=(7.1, 3.62)); f.subplots_adjust(wspace=.03, hspace=.03)
    nm = 'Racoon'; U = io.load(nm); C, T, H = S.encrypt(U, K, NONCE)
    D = [C] + [S.decrypt(C, H, S.user_key(K, H, l), T)[0] for l in (1, 2, 3)]
    for v in range(8):
        cm = cam(nm, F(U), 45 * v, 300)
        for i, X in enumerate(D):
            a = ax[i, v]; a.imshow(show(X, cm), interpolation='lanczos'); a.set_xticks([]); a.set_yticks([]); [s.set(visible=True, linewidth=.4, color='#999999') for s in a.spines.values()]
            if i == 0: a.set_title('%d°' % (45 * v))
            if v == 0: a.set_ylabel(['No key', 'Level 1', 'Level 2', 'Level 3'][i])
    out(f, 'fig_orbit')
def anatomy():
    """prelim figure: centres, single ellipsoids (zoom), base colour, view colour"""
    from matplotlib.collections import EllipseCollection
    from matplotlib.patches import Rectangle
    U = io.load('Racoon'); X = F(U).copy(); f, ax = plt.subplots(1, 4, figsize=(7.1, 1.95)); f.subplots_adjust(wspace=.06)
    cm = cam('Racoon', X, 0, 480); dots = X.copy(); dots[:, 3:6] = np.minimum(dots[:, 3:6], -7.3); dots[:, 10] = 5
    for i, im in ((0, show(dots[:, :14], cm)), (2, show(X[:, :14], cm)), (3, show(X, cm))): ax[i].imshow(im, interpolation='lanczos')
    x0, y0, w = ZOOM
    _, V, al, u, v, z, C, D, M, sc = Rn.project(X[:, :14], cm); near = (u > x0 - 5) & (u < x0 + w + 5) & (v > y0 - 5) & (v < y0 + w + 5) & (al > .5) & (sc.max(1) < np.quantile(sc.max(1), .99))
    j = np.flatnonzero(near)[::-1]; e, Q = np.linalg.eigh(C[j] - .3 * np.eye(2)); r = 2 * np.sqrt(np.maximum(e, 1e-6)); col = np.clip(.5 + .28209479 * V[j, 11:14], 0, 1)
    ax[1].add_collection(EllipseCollection(2 * r[:, 1] * .8, 2 * r[:, 0] * .8, np.degrees(np.arctan2(Q[:, 1, 1], Q[:, 0, 1])), units='xy', offsets=np.c_[u[j], v[j]], transOffset=ax[1].transData, facecolors=col, edgecolors='k', linewidths=.12, rasterized=True))
    ax[1].set(xlim=(x0, x0 + w), ylim=(y0 + w, y0), aspect='equal')
    ax[2].add_patch(Rectangle((x0, y0), w, w, fill=False, ec=O, lw=1.1))
    for a, t in zip(ax, ['(a) Centres only', '(b) Ellipsoids, zoom', '(c) Base colour, level 2', '(d) View colour, level 3']): a.set_title(t); a.set_xticks([]); a.set_yticks([]); [q.set(visible=True, linewidth=.4, color='#999999') for q in a.spines.values()]
    [q.set(color=O, linewidth=1.1) for q in ax[1].spines.values()]; out(f, 'fig_anatomy')
def ordinals():
    f, ax = plt.subplots(1, 3, figsize=(7.1, 1.9)); f.subplots_adjust(wspace=.33)
    x = np.concatenate([-np.logspace(38, -38, 400), np.logspace(-38, 38, 400)]).astype(np.float32); o = S.to_ord(np.ascontiguousarray(x).view(np.uint32)).astype(float) / 2**32
    ax[0].plot(np.sign(x) * (np.log10(np.abs(x.astype(float))) + 39), o, color=B, lw=1.2); ax[0].set_xticks([-77, -39, 0, 39, 77], ['$-10^{38}$', '$-1$', '0', '1', '$10^{38}$']); ax[0].set_ylabel(r'ordinal / $2^{32}$'); ax[0].set_xlabel('float value'); ax[0].set_title('(a) Order-keeping map')
    U = io.load('Biker'); C, T, H = S.encrypt(U, K, NONCE); q = io.names(14); e = np.linspace(-6, 6, 121)
    ax[1].hist(F(U)[:, 0], e, color=B, label='plain', density=True, histtype='stepfilled', alpha=.8); ax[1].hist(F(C)[:, 0], e, color=O, label='encrypted', density=True, histtype='step', lw=1); ax[1].set_yscale('log'); ax[1].set_xlabel('$x$ coordinate'); ax[1].set_ylabel('density'); ax[1].legend(frameon=False, loc='upper right', fontsize=6, handlelength=1, bbox_to_anchor=(1.06, 1.02)); ax[1].set_title('(b) As float values'); ax[1].set_xlim(-4, 6); ax[1].set_xticks([-4, -2, 0, 2, 4])
    b = np.arange(257) / 256; hp = np.bincount(bits8(U, H)[:, 0], minlength=256) / len(U) * 256; hc = np.bincount(bits8(C, H)[:, 0], minlength=256) / len(U) * 256
    ax[2].stairs(hp, b, fill=True, color=B, alpha=.8, baseline=1e-4); ax[2].stairs(hc, b, color=O, lw=1); ax[2].set_yscale('log'); ax[2].set_ylim(1e-3, 300); ax[2].set_xlabel('position inside the public range'); ax[2].set_ylabel('density'); ax[2].set_title('(c) As ordinals'); out(f, 'fig_ordinals')
def hists():
    f, ax = plt.subplots(2, 5, figsize=(7.1, 2.7), sharex=True, sharey=True); f.subplots_adjust(wspace=.12, hspace=.14); r = {n: res('stat_' + n) for n in NAMES}; b = np.arange(257)
    for j, nm in enumerate(NAMES):
        n = sum(r[nm]['hist']['x'])
        for i, (k, l) in enumerate((('x', '$x$ coordinate'), ('f_dc_0', 'red base colour'))):
            a = ax[i, j]; a.stairs(np.array(r[nm]['hist_plain'][k]) / n * 256, b, fill=True, color=B, alpha=.75, label='plain', baseline=1e-4); a.stairs(np.array(r[nm]['hist'][k]) / n * 256, b, color=O, lw=.9, label='encrypted'); a.set_yscale('log'); a.set_ylim(1e-3, 300); a.set_xlim(0, 256); a.set_xticks([0, 100, 200])
            if j == 0: a.set_ylabel(l + '\nrelative frequency')
            if i == 0: a.set_title(nm)
            if i == 1: a.set_xlabel('bin (0-255)')
    ax[0, 0].legend(frameon=False, loc='upper left', handlelength=1.2); out(f, 'fig_hist')
def corr():
    r = res('stat_Racoon'); q = ['x', 'y', 'z', 's0', 's1', 's2', 'r0', 'r1', 'r2', 'r3', 'op', 'dc0', 'dc1', 'dc2']; f, ax = plt.subplots(1, 4, figsize=(7.1, 1.95), gridspec_kw=dict(wspace=.72, width_ratios=[1, 1, 1.25, 1.25]))
    for a, x, y, t, c, m in ((ax[0], 'p', 'pn', '(a) Plain', B, 1), (ax[1], 'c', 'cn', '(b) Encrypted', O, 256)): a.scatter(np.array(r['scatter'][x]) / m, np.array(r['scatter'][y]) / m, s=.6, color=c, alpha=.5, linewidths=0, rasterized=True); a.set(xlim=(0, 1), ylim=(0, 1), xlabel='red of a splat', ylabel='red of its nearest splat', title=t, aspect='equal', xticks=[0, .5, 1], yticks=[0, .5, 1])
    for a, k, t in ((ax[2], 'cor_plain', '(c) Plain'), (ax[3], 'cor', '(d) Encrypted')):
        im = a.imshow(r[k]['matrix'], cmap='PuOr_r', vmin=-1, vmax=1); a.set_xticks(range(0, 14, 2), q[::2], rotation=90, fontsize=5.5); a.set_yticks(range(0, 14, 2), q[::2], fontsize=5.5); a.set_title(t); f.colorbar(im, ax=a, fraction=.046, pad=.04)
    out(f, 'fig_corr')
def order():
    r = res('order'); k = ['shuffle', 'sort by position', 'delete 0.001%', 'delete 10%', 'delete 50%', 'delete 99%', 'crop to centre']; f, a = plt.subplots(figsize=(7.1, 1.9)); x = np.arange(len(k))
    for i, (m, l, c) in enumerate((('ours', 'SplatSeal', B), ('cbc', 'AES-CBC', Y), ('ctr', 'AES-CTR', O))):
        v = np.array([[r[n][q][m] for n in NAMES] for q in k]); a.bar(x + (i - 1) * .27, v.mean(1), .25, color=c, label=l); a.errorbar(x + (i - 1) * .27, v.mean(1), [v.mean(1) - v.min(1), v.max(1) - v.mean(1)], fmt='none', color='k', lw=.6, capsize=1.5)
        for j, u in enumerate(v.mean(1)): a.text(x[j] + (i - 1) * .27, v[j].max() + 2, '%.0f' % u if u > 99.9 else '%.1f' % u, ha='center', fontsize=6)
    a.set_xticks(x, ['Shuffle', 'Sort by\nposition', 'Delete\n0.001%', 'Delete\n10%', 'Delete\n50%', 'Delete\n99%', 'Crop to\ncentre']); a.set_ylabel('exactly recovered (%)'); a.set_ylim(0, 112); a.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.2)); out(f, 'fig_order')
def damage():
    r = res('tags'); f = plt.figure(figsize=(7.1, 3.1)); g = f.add_gridspec(2, 5, wspace=.06, hspace=.12, width_ratios=[1.55, .28, 1, 1, 1])
    for i, nm in enumerate(('Biker', 'Lizard')):
        a = f.add_subplot(g[i, 0]); s = list(r[nm]['damage']); x = [100 * float(v) for v in s]; a.semilogx(x, [r[nm]['damage'][v]['psnr'] for v in s], '-o', ms=3, color=B, label='damaged splats dropped'); a.semilogx(x, [r[nm]['damage'][v]['psnr_nocheck'] for v in s], '--s', ms=3, color=O, label='tags ignored'); a.set_ylabel(nm + '\nPSNR (dB)'); a.set_ylim(0, 90)
        if i == 0: a.legend(frameon=False, fontsize=6, loc='upper right', bbox_to_anchor=(1.03, 1.08)); a.set_xticklabels([])
        else: a.set_xlabel('splats hit by a bit error (%)')
        z = np.load(os.path.join(RES, 'damage_%s.npz' % nm))
        for j, (k, t) in enumerate((('raw0.1', '10% hit, tags ignored'), ('drop0.1', '10% hit, dropped'), ('drop0.5', '50% hit, dropped'))):
            a = f.add_subplot(g[i, j + 2]); a.imshow(z[k], interpolation='lanczos'); a.set_xticks([]); a.set_yticks([]); [q.set(visible=True, linewidth=.4, color='#999999') for q in a.spines.values()]
            if i == 0: a.set_title(t, fontsize=7.5)
    out(f, 'fig_damage')
def keys():
    r = res('sens_Lizard'); f, ax = plt.subplots(1, 3, figsize=(7.1, 1.8), gridspec_kw=dict(wspace=.62, width_ratios=[1.25, .85, 1.25]))
    for a, i, y in ((ax[0], 1, 'mean change (% of range)'),):
        a.scatter(range(256), np.array(r['key'])[:, 1], s=4, color=B, label='key bit'); a.scatter(range(128), np.array(r['nonce'])[:, 1], s=4, color=O, marker='^', label='nonce bit'); a.axhline(100 / 3, color='k', lw=.6, ls='--'); a.set(xlabel='flipped bit', ylabel=y, title='(a) Cipher difference', ylim=(32.8, 33.9)); a.legend(frameon=False, ncol=2, loc='upper right', handletextpad=.1, columnspacing=1)
    t = res('tags')['Lizard']; b = [int(x) for x in t['trunc']]; ax[1].semilogy(b, np.array(list(t['trunc'].values())) / t['trials'], 'o', color=B, ms=3.5, label='measured'); ax[1].semilogy(b, 2. ** -np.array(b), '-', color=GR, lw=.8, label='$2^{-t}$'); ax[1].set(xlabel='tag length $t$ (bits)', ylabel='accepted forgeries', title='(b) Shortened tags'); ax[1].legend(frameon=False, loc='upper right', fontsize=6.5, handlelength=1.2, bbox_to_anchor=(1.12, 1.04)); ax[1].set_xlim(3, 17)
    q = res('ablation')['rounds']; x = [int(k) for k in q]
    M = np.array([[q[str(i)][k] for i in x] for k in ('enc_first', 'enc_second', 'dec_first', 'dec_second')]); a = ax[2]; a.imshow(M, cmap='Blues', vmin=0, vmax=130, aspect='auto')
    for (i, j), v in np.ndenumerate(M): a.text(j, i, '%.0f' % v, ha='center', va='center', fontsize=7, color='w' if v > 80 else 'k')
    a.set_xticks(range(len(x)), x); a.set_yticks(range(4), ['encrypt, part A', 'encrypt, part B', 'decrypt, part A', 'decrypt, part B']); a.tick_params(length=0); [z.set_visible(False) for z in a.spines.values()]
    a.set_xticks(np.arange(.5, len(x) - 1), minor=True); a.set_yticks(np.arange(.5, 3), minor=True); a.grid(which='minor', color='w', lw=1.2); a.tick_params(which='minor', length=0); a.set(xlabel='rounds', title='(c) Values changed (%)'); out(f, 'fig_keys')
def speed():
    r = res('speed'); f, ax = plt.subplots(1, 2, figsize=(7.1, 1.9), gridspec_kw=dict(wspace=.28)); x = np.arange(5)
    for i, (k, c) in enumerate((('enc1', '#9ecae1'), ('enc2', '#4292c6'), ('enc4', '#08519c'))): ax[0].bar(x + (i - 1) * .27, [r[n]['mb'] / r[n][k] for n in NAMES], .25, color=c, label='%s thread%s' % (k[-1], '' if k[-1] == '1' else 's'))
    ax[0].set_xticks(x, NAMES); ax[0].set_ylabel('encryption (MB/s)'); ax[0].legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.2))
    mb = np.array([r[n]['mb'] for n in NAMES]); g = np.array([4, 300])
    for k, l, c, m in (('enc4', 'encrypt', B, 'o'), ('dec4', 'decrypt, all levels', O, 's'), ('dec_l1', 'decrypt, level 1', G, '^')): ax[1].loglog(mb, [r[n][k] for n in NAMES], m, color=c, ms=4, label=l, zorder=3)
    ax[1].loglog(g, g * np.exp(np.mean(np.log([r[n]['enc4'] / r[n]['mb'] for n in NAMES]))), '--', color=GR, lw=.8, label='proportional to size', zorder=1)
    ax[1].set(xlabel='size of the scene values (MB)', ylabel='time (s)'); ax[1].legend(frameon=False, fontsize=6.5); out(f, 'fig_speed')
if __name__ == '__main__':
    import sys
    for n in (sys.argv[1:] or ['views', 'orbit', 'anatomy', 'ordinals', 'hists', 'corr', 'order', 'damage', 'keys', 'speed']): globals()[n]()
