# A converted model is a new item: rounding the weights to 8 bits changes every byte, so it needs its own hash and its own entry.
scale = np.abs(W).max() / 127
W8 = np.round(W.astype(np.float32) / scale).astype(np.int8)
Q = tempfile.mkdtemp(); open(os.path.join(Q, "weights.bin"), "wb").write(W8.tobytes()); shutil.copy(os.path.join(MODEL, "config.json"), Q)
print("parent:", sha256(os.path.join(MODEL, "weights.bin"))[:16], " child:", sha256(os.path.join(Q, "weights.bin"))[:16])
print("child against the parent's signature:", check(Q, SIG, pub))
# A small AI bill of materials (CycloneDX 1.7 layout): the model, where it came from, its data and its libraries.
BOM = {"bomFormat": "CycloneDX", "specVersion": "1.7", "version": 1, "components": [
  {"type": "machine-learning-model", "bom-ref": "m-int8", "name": "practice-model", "version": "int8",
   "hashes": [{"alg": "SHA-256", "content": sha256(os.path.join(Q, "weights.bin"))}],
   "pedigree": {"ancestors": [{"type": "machine-learning-model", "name": "practice-model", "version": "f16",
                               "hashes": [{"alg": "SHA-256", "content": M["weights.bin"]}]}],
                "notes": "rounded to 8 bits, one scale for the whole matrix"},
   "modelCard": {"modelParameters": {"task": "text-generation", "datasets": [{"ref": "d-practice"}]}}},
  {"type": "data", "bom-ref": "d-practice", "name": "practice data", "data": [{"type": "dataset", "name": "random numbers, seed 77"}]},
  {"type": "library", "name": "numpy", "version": np.__version__, "purl": f"pkg:pypi/numpy@{np.__version__}", "licenses": [{"license": {"name": "BSD-3-Clause"}}]},
]}
print(json.dumps(BOM, indent=1)[:600], "…")
