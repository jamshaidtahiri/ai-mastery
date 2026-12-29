def verify(folder, manifest):
    """On the air-gapped side: every listed file present with the same hash, and nothing extra."""
    problems = []
    here = {os.path.relpath(os.path.join(r, f), folder) for r, _, fs in os.walk(folder) for f in fs} - {"MANIFEST.json"}
    for rel, v in manifest.items():
        p = os.path.join(folder, rel)
        if not os.path.exists(p): problems.append(f"missing: {rel}")
        elif sha256(p) != v["sha256"]: problems.append(f"changed: {rel}")
    problems += [f"not in the manifest: {rel}" for rel in sorted(here - set(manifest))]
    return problems
print("as carried:", verify(B, M) or "all files match")
# what can happen on the way: a changed byte, a file added, a file left behind
C = tempfile.mkdtemp(); shutil.copytree(B, C, dirs_exist_ok=True)
p = os.path.join(C, "model", "charlm-q4_0.gguf"); b = bytearray(open(p, "rb").read()); b[1000] ^= 1; open(p, "wb").write(b)
open(os.path.join(C, "wheels", "helper-1.0-py3-none-any.whl"), "wb").write(b"extra")
os.remove(os.path.join(C, "config.json"))
for line in verify(C, M): print("  ", line)
