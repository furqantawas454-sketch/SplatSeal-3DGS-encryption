"""Downloads the five public test scenes into data/ (about 61 MB) and runs a quick round-trip test on Guitar."""
import os, urllib.request
import splatio as io
G = 'https://raw.githubusercontent.com/'
URL = {
    'gs_Skull.splat': G + 'BabylonJS/Assets/master/splats/gs_Skull.splat',
    'guitar.ply': G + 'playcanvas/engine/v1.70.0/examples/assets/splats/guitar.ply',
    'biker.ply': G + 'playcanvas/engine/v1.70.0/examples/assets/splats/biker.ply',
    'hornedlizard.spz': G + 'nianticlabs/spz/main/samples/hornedlizard.spz',
    'racoonfamily.spz': G + 'nianticlabs/spz/main/samples/racoonfamily.spz',
}
os.makedirs(io.DATA, exist_ok=True)
for name, url in URL.items():
    path = os.path.join(io.DATA, name)
    if not os.path.exists(path):
        print('downloading', name)
        urllib.request.urlretrieve(url, path)

import splatseal as S
U = io.load('Guitar')
key = bytes(range(32))
C, tags, header = S.encrypt(U, key)
P, valid, whole = S.decrypt(C, header, S.user_key(key, header, 2), tags)
print('exact:', bool((P == U).all()), '| all tags valid:', bool(valid.all()), '| scene complete:', whole)
