# The real thing, in Colab or on your own computer: download on the connected side, install with no index at all.
import subprocess, sys
if "pyodide" in sys.modules:
    print("Skipped: the browser lab cannot run pip downloads. Open the notebook in Colab.")
else:
    W = tempfile.mkdtemp()
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "-d", W, "idna==3.22"], check=True)
    lock = "".join(f"{f.split('-')[0].lower()}=={f.split('-')[1]} --hash=sha256:{sha256(os.path.join(W, f))}\n" for f in os.listdir(W))
    open(os.path.join(W, "requirements.lock"), "w").write(lock); print(lock)
    env = dict(os.environ, HTTPS_PROXY="http://127.0.0.1:9", HTTP_PROXY="http://127.0.0.1:9")   # any attempt to reach the internet now fails
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--find-links", W, "--require-hashes", "-r", os.path.join(W, "requirements.lock"),
                        "--target", os.path.join(W, "site")], capture_output=True, text=True, env=env)
    print("offline install:", "ok" if r.returncode == 0 else r.stdout[-300:] + r.stderr[-300:])
