# A model folder to practise on: weights, a config, and a manifest of every file's SHA-256.
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()
def manifest(folder):
    return {f: sha256(os.path.join(folder, f)) for f in sorted(os.listdir(folder))}
def manifest_bytes(m):
    return json.dumps(m, sort_keys=True, separators=(",", ":")).encode()   # one fixed spelling, so both sides sign the same bytes
rng = np.random.default_rng(77)
W = rng.normal(0, 0.05, size=(128, 128)).astype(np.float16)   # stands in for a model's weights
MODEL = tempfile.mkdtemp()
open(os.path.join(MODEL, "weights.bin"), "wb").write(W.tobytes())
open(os.path.join(MODEL, "config.json"), "w").write(json.dumps({"layers": 4, "width": 128, "max_context": 128}))
M = manifest(MODEL)
for k, v in M.items(): print(f"{k:<12} {v[:16]}…")
