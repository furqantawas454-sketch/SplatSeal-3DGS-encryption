# SplatSeal: order-free encryption of 3D Gaussian splatting scenes

Code for the paper *Order-Free and Range-Preserving Encryption of 3D Gaussian Splatting Scenes with Three Access Levels* (Furqan Ahmad).

SplatSeal encrypts every splat of a scene as one block and never uses its position in the file. Encrypted scenes can be sorted, pruned, cropped or merged, and every splat that is left still decrypts bit for bit.

* 256-bit key and a public 128-bit nonce, fresh for every encryption
* All encrypted values are finite floats inside a public range, so the PLY file still opens
* Three access levels: geometry, base colour, view-dependent colour. A higher key gives the lower ones
* A 90-bit tag per splat (stored in `nx, ny, nz`) and a 128-bit tag for the whole scene

## Quick use

```python
import splatseal as S, splatio as io
U = io.read_ply('scene.ply')                      # (n, d) array of 32-bit float patterns, d = 14 or 59
C, tags, header = S.encrypt(U, key)               # key: 32 bytes
io.write_ply('scene_enc.ply', C, tags, header)

C, tags, header = io.read_ply('scene_enc.ply', extra=True)
user = S.user_key(key, header, 2)                 # level 1, 2 or 3; this is what a user receives
P, valid, whole = S.decrypt(C, header, user, tags)  # opened values, valid splats, "scene is complete"
```

## Requirements and running

Python 3.10 or newer, then `pip install -r requirements.txt` and `./run_all.sh`. Script 00 downloads the five scenes into `data/`. Lizard and Racoon need a few GB of memory. Script 08 also needs Node.js and two versions of the PlayCanvas tool:

```
npm install --prefix v2 @playcanvas/splat-transform@2.7.1
npm install --prefix v3 @playcanvas/splat-transform@3.13.1
export SPLAT_TOOLS=v2=$PWD/v2/node_modules/.bin/splat-transform,v3=$PWD/v3/node_modules/.bin/splat-transform
```

The measured values of the paper are in `results/`, so scripts 12 and 13 can be run without repeating the experiments. The key and nonce in `common.py` are for tests only.

## Files

| File | Purpose |
|---|---|
| `splatseal.py` | The cipher: range mapping, key chain, keyed function, Feistel levels, tags |
| `splatio.py` | Readers for PLY, SPLAT and SPZ (version 2), PLY writer |
| `render.py` | CPU renderer for the pictures |
| `common.py` | Test key, cameras, PSNR, SSIM, helper functions |

## Scripts, figures and tables

| Script | Produces |
|---|---|
| `00_download_scenes.py` | Test scenes and a quick round-trip test |
| `01_scenes_and_views.py SCENE` | Table 1 (scenes), Table 2 (quality per level), data for Figs. 5 and 6 |
| `02_order_free.py` | Table 3 (edited files), merge test, data for Fig. 7 |
| `03_statistics.py SCENE` | Table 9 (uniformity, entropy), Table 10 (correlation), data for Figs. 10 and 11 |
| `04_sensitivity.py SCENE` | Table 6 (key and nonce), Table 7 (plain scene), data for Fig. 9(a) |
| `05_tags_and_damage.py` | Table 11 (tampering), data for Figs. 8 and 9(b) |
| `06_ablation.py` | Table 14 (ablation), data for Fig. 9(c) |
| `07_speed.py` | Table 13 (speed), data for Fig. 12 |
| `08_tools.py` | Table 4 (splat-transform and plyfile) |
| `09_special.py` | Table 12 (generated scenes) |
| `10_chi_nonces.py` | Chi-square test over 300 nonces (Section 7.4) |
| `11_npcr8.py` | SplatSeal rows of Table 8 (NPCR and UACI) |
| `12_figures.py` | Figs. 1, 2 and 5 to 12 |
| `13_tables.py` | LaTeX files of the measured tables, written to `paper/` |

Figs. 3 and 4 are drawn in LaTeX. Tables 5 and 15 and the other rows of Table 8 use values from the cited papers.

## Test scenes

Skull: BabylonJS Assets. Guitar and Biker: PlayCanvas engine v1.70.0. Lizard and Racoon: Niantic SPZ samples. The scenes are not included here; please follow the licences of their owners.

## Limits

Use a new nonce for every encryption. Equal splats give equal ciphertexts, so remove duplicates first. Tools that compute new values, such as rotation, lossy compression or splat-transform 3.13.1 (which recomputes the opacity), break the splats, and the tags report it. Everyone with a level key can also create tags.

## License

MIT, see `LICENSE`.
