"""Lesson 76: install the bundle on a 'machine' with no network at all (a Linux network namespace with only loopback), with every
file's hash checked; then the same with a changed wheel, a missing wheel, and an ordinary install that wants the internet."""
import subprocess, sys, os, time, json, shutil, hashlib
R = {}
def ns(cmd, cwd="."):
    """Run a shell command inside a new network namespace: no network interfaces except a loopback that is down."""
    t = time.perf_counter(); p = subprocess.run(["unshare", "-n", "bash", "-c", cmd], capture_output=True, text=True, cwd=cwd)
    return p.returncode, round(time.perf_counter() - t, 2), (p.stdout + p.stderr)
def fresh(env):
    shutil.rmtree(env, ignore_errors=True); subprocess.run([sys.executable, "-m", "venv", env], check=True)
PIP = "--no-index --find-links bundle/wheels --require-hashes -r bundle/requirements.lock"
# 0. is there really no network in the namespace?
rc, dt, out = ns(f"{sys.executable} -c \"import socket; socket.create_connection(('pypi.org', 443), timeout=5)\"")
R["network_in_namespace"] = "none" if rc != 0 else "reachable"; R["network_error"] = out.strip().splitlines()[-1][:120]
# 1. the bundle installs with no network
fresh("venv-ok"); rc, dt, out = ns(f"venv-ok/bin/pip install -q {PIP}")
rc2, _, out2 = ns("venv-ok/bin/python -c \"import numpy, gguf, cryptography; print(numpy.__version__, cryptography.__version__)\"")
R["install"] = dict(rc=rc, seconds=dt, imports=out2.strip())
# 2. an ordinary install, which needs the internet, fails
fresh("venv-net"); rc, dt, out = ns("venv-net/bin/pip install -q --retries 0 --timeout 3 numpy")
R["ordinary_install"] = dict(rc=rc, seconds=dt, last=out.strip().splitlines()[-1][:160])
# 3. one byte changed in one wheel: refused
shutil.copytree("bundle", "bundle-bad", dirs_exist_ok=True)
w = [f for f in os.listdir("bundle-bad/wheels") if f.startswith("idna")][0]; p = os.path.join("bundle-bad/wheels", w)
b = bytearray(open(p, "rb").read()); b[len(b) // 2] ^= 1; open(p, "wb").write(b)
fresh("venv-bad"); rc, dt, out = ns("venv-bad/bin/pip install -q --no-index --find-links bundle-bad/wheels --require-hashes -r bundle-bad/requirements.lock")
R["changed_wheel"] = dict(rc=rc, says=[l.strip() for l in out.splitlines() if "hash" in l.lower() or "THESE PACKAGES" in l][:3])
# 4. a wheel left behind: refused, and it names what is missing
shutil.rmtree("bundle-bad"); shutil.copytree("bundle", "bundle-bad")
os.remove(os.path.join("bundle-bad/wheels", [f for f in os.listdir("bundle-bad/wheels") if f.startswith("pycparser")][0]))
fresh("venv-miss"); rc, dt, out = ns("venv-miss/bin/pip install -q --no-index --find-links bundle-bad/wheels --require-hashes -r bundle-bad/requirements.lock")
R["missing_wheel"] = dict(rc=rc, says=[l.strip() for l in out.splitlines() if "ERROR" in l][:2])
shutil.rmtree("bundle-bad")
for e in ("venv-ok", "venv-net", "venv-bad", "venv-miss"): shutil.rmtree(e, ignore_errors=True)
# 5. the bundle itself: what goes on the stick
R["bundle"] = {d: dict(files=len(os.listdir(os.path.join("bundle", d))), bytes=sum(os.path.getsize(os.path.join("bundle", d, f)) for f in os.listdir(os.path.join("bundle", d)))) for d in ("wheels", "model")}
json.dump(R, open("r.json", "w"), indent=1); print(json.dumps(R, indent=1))
