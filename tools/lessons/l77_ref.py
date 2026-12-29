"""Lesson 77 experiment: sign a model folder with OpenSSF's model-signing tool (key method, offline, no network) and with 20 lines of
our own (Ed25519 over a manifest), then tamper with it; a bill of materials in CycloneDX 1.7; and what loading a pickle can do."""
import subprocess, time, json, os, shutil, hashlib, base64, pickle, io, sys
R = {}
MS = "/home/user/s12/l77/ms/bin/model_signing"
def ns(args):
    t = time.perf_counter(); p = subprocess.run(["unshare", "-n"] + args, capture_output=True, text=True)
    return p.returncode == 0, round(time.perf_counter() - t, 3), (p.stdout + p.stderr).strip().splitlines()[-1][:140]
ok, dt, msg = ns([MS, "sign", "key", "model", "--private_key", "ec.key", "--signature", "model.sig"]); R["sign"] = dict(ok=ok, seconds=dt)
ok, dt, msg = ns([MS, "verify", "key", "model", "--public_key", "ec.pub", "--signature", "model.sig"]); R["verify"] = dict(ok=ok, seconds=dt, says=msg)
env = json.load(open("model.sig")); st = json.loads(base64.b64decode(env["dsseEnvelope"]["payload"]))
R["statement"] = dict(type=st["_type"], predicateType=st["predicateType"], subject=st["subject"][0]["name"],
                      files=[r["name"] for r in st["predicate"]["resources"]], tlog_entries=len(env["verificationMaterial"]["tlogEntries"]))
def tamper(name, fn):
    shutil.rmtree("model-t", ignore_errors=True); shutil.copytree("model", "model-t"); fn("model-t")
    ok, dt, msg = ns([MS, "verify", "key", "model-t", "--public_key", "ec.pub", "--signature", "model.sig"])
    R.setdefault("tamper", {})[name] = dict(verified=ok, says=msg)
def flip(d):
    p = os.path.join(d, "charlm-q4_0.gguf"); b = bytearray(open(p, "rb").read()); b[300000] ^= 1; open(p, "wb").write(b)
tamper("one bit of the model changed", flip)
tamper("config changed", lambda d: open(os.path.join(d, "config.json"), "w").write('{"model": "charlm-q4_0.gguf", "max_context": 100000}'))
tamper("file added", lambda d: open(os.path.join(d, "extra.py"), "w").write("print('hello')"))
tamper("file removed", lambda d: os.remove(os.path.join(d, "config.json")))
# the wrong public key
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import serialization as S
open("other.pub", "wb").write(ec.generate_private_key(ec.SECP256R1()).public_key().public_bytes(S.Encoding.PEM, S.PublicFormat.SubjectPublicKeyInfo))
ok, dt, msg = ns([MS, "verify", "key", "model", "--public_key", "other.pub", "--signature", "model.sig"]); R["wrong_key"] = dict(verified=ok, says=msg)
shutil.rmtree("model-t", ignore_errors=True)
# ---------- our own: Ed25519 over the manifest
from cryptography.hazmat.primitives.asymmetric import ed25519
key = ed25519.Ed25519PrivateKey.generate(); pub = key.public_key()
def manifest(d): return {f: hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest() for f in sorted(os.listdir(d))}
t = time.perf_counter(); M = json.dumps(manifest("model"), sort_keys=True).encode(); h = time.perf_counter() - t
t = time.perf_counter()
for _ in range(1000): sig = key.sign(M)
s = (time.perf_counter() - t) / 1000
t = time.perf_counter()
for _ in range(1000): pub.verify(sig, M)
v = (time.perf_counter() - t) / 1000
R["ed25519"] = dict(hash_ms=round(h * 1000, 2), sign_us=round(s * 1e6, 1), verify_us=round(v * 1e6, 1), sig_bytes=len(sig), pub_bytes=32, manifest_bytes=len(M))
# ---------- what a pickle can do when loaded (harmless here: it only prints)
class Payload:
    def __reduce__(self): return (print, ("This line was printed by loading a file, not by any code you wrote.",))
blob = pickle.dumps(Payload()); buf = io.StringIO(); old = sys.stdout; sys.stdout = buf
pickle.loads(blob); sys.stdout = old
R["pickle"] = dict(ran=buf.getvalue().strip(), bytes=len(blob))
import torch
open("payload.pt", "wb").write(blob)
try:
    torch.load("payload.pt"); R["torch_load_default"] = "loaded"
except Exception as e:
    R["torch_load_default"] = type(e).__name__ + ": " + str(e).splitlines()[0][:150]
R["torch"] = torch.__version__
json.dump(R, open("r.json", "w"), indent=1); print(json.dumps(R, indent=1))
