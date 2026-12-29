import sys
if sys.platform == "emscripten":          # JupyterLite: Python compiled to WebAssembly
    import piplite
    await piplite.install(["cryptography"])
import os, json, hashlib, hmac, tempfile, shutil, copy, random
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.exceptions import InvalidSignature
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def canon(x): return json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
# ---- the connected side: a quantised model, its parent's hash, its config, and the wheels it needs (small stand-in files)
rng = random.Random(12)
SRC = tempfile.mkdtemp()
os.makedirs(os.path.join(SRC, "model")); os.makedirs(os.path.join(SRC, "wheels"))
open(os.path.join(SRC, "model", "fault-reader-q4_0.gguf"), "wb").write(b"GGUF" + bytes(rng.getrandbits(8) for _ in range(150_000)))
PARENT_SHA = hashlib.sha256(b"the F16 parent, which stays on the connected side").hexdigest()
open(os.path.join(SRC, "config.json"), "w").write(json.dumps({"model": "model/fault-reader-q4_0.gguf", "max_context": 2048, "threads": 4}))
WHEELS = {"numpy-2.3.5-cp312-cp312-manylinux_2_28_aarch64.whl": "BSD-3-Clause", "gguf-0.19.0-py3-none-any.whl": "MIT",
          "cryptography-46.0.3-cp311-abi3-manylinux_2_28_aarch64.whl": "Apache-2.0 OR BSD-3-Clause", "idna-3.22-py3-none-any.whl": "BSD-3-Clause"}
for w in WHEELS: open(os.path.join(SRC, "wheels", w), "wb").write(bytes(rng.getrandbits(8) for _ in range(20_000)))
PUBLISHER = ed25519.Ed25519PrivateKey.generate(); PUB = PUBLISHER.public_key()      # private key stays on the connected side
LOGGER_KEY = os.urandom(32); HEAD_KEY = ed25519.Ed25519PrivateKey.generate(); HEAD_PUB = HEAD_KEY.public_key()   # held by the logging service
def files(folder):
    out = []
    for root, _, fs in os.walk(folder):
        for f in sorted(fs): out.append(os.path.relpath(os.path.join(root, f), folder))
    return sorted(out)
def copy_bundle(src):
    d = tempfile.mkdtemp(); shutil.rmtree(d); shutil.copytree(src, d); return d
ROLES = {"mechanic": {"log", "parts"}, "technician": {"log", "parts", "calc", "set_param"}, "lead": {"log", "parts", "calc", "set_param", "order"}}
TASK_NEEDS = {"read a fault": {"log", "calc", "parts"}, "change a limit": {"log", "set_param"}, "order a part": {"parts", "order"}}
ACTS = {"set_param", "order"}
EVENTS = [{"step": "far side check", "result": "ok"}, {"step": "install", "result": "4 wheels"},          # what step 6 records
          {"step": "decide", "who": "mechanic", "tool": "order", "result": "deny: not in role"}]
print("bundle source:", files(SRC))
