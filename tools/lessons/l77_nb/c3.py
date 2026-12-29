# Signed is not safe: a pickle file runs code when it is loaded. This one only prints a line.
class Payload:
    def __reduce__(self):                       # pickle calls this to learn how to rebuild the object...
        return (print, ("This line was printed by loading a file, not by any code you wrote.",))   # ...and runs it on load
BLOB = pickle.dumps({"weights": [0.1, 0.2], "extra": Payload()})
P = tempfile.mkdtemp(); open(os.path.join(P, "model.pkl"), "wb").write(BLOB)
k2 = ed25519.Ed25519PrivateKey.generate(); s2 = k2.sign(manifest_bytes(manifest(P)))
print("signature on the pickle folder:", check(P, s2, k2.public_key()))
obj = pickle.loads(open(os.path.join(P, "model.pkl"), "rb").read())   # the signature verified, and the code still ran
# What a scanner sees: the instructions inside the file. STACK_GLOBAL fetches a function by name; REDUCE calls it.
print("instructions that fetch or call:", [op.name for op, arg, _ in pickletools.genops(BLOB) if op.name in ("GLOBAL", "STACK_GLOBAL", "REDUCE")])
