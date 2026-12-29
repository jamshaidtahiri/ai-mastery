import os, json, hashlib, tempfile, shutil
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()
def make_manifest(folder):
    """Every file in the bundle with its size and SHA-256, written before the bundle leaves the connected side."""
    out = {}
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            p = os.path.join(root, f); rel = os.path.relpath(p, folder)
            if rel != "MANIFEST.json": out[rel] = dict(bytes=os.path.getsize(p), sha256=sha256(p))
    return out
# a small bundle to practise on: a model file, a config and a wheel-shaped file
B = tempfile.mkdtemp(); os.makedirs(os.path.join(B, "model")); os.makedirs(os.path.join(B, "wheels"))
open(os.path.join(B, "model", "charlm-q4_0.gguf"), "wb").write(os.urandom(200_000))
open(os.path.join(B, "config.json"), "w").write(json.dumps({"model": "model/charlm-q4_0.gguf", "max_context": 2048}))
open(os.path.join(B, "wheels", "idna-3.22-py3-none-any.whl"), "wb").write(os.urandom(70_000))
M = make_manifest(B); json.dump(M, open(os.path.join(B, "MANIFEST.json"), "w"), indent=1)
for k, v in M.items(): print(f"{k:<40} {v['bytes']:>8} {v['sha256'][:16]}…")
