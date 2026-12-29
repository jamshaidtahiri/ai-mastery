# Sign the manifest with a private key; anyone with the public key can check it, offline.
key = ed25519.Ed25519PrivateKey.generate()          # made once by the publisher and kept secret
pub = key.public_key()                              # given to everyone who installs; 32 bytes
SIG = key.sign(manifest_bytes(M))
print("signature:", len(SIG), "bytes;  public key:", len(pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)), "bytes")
def check(folder, sig, public_key):
    try:
        public_key.verify(sig, manifest_bytes(manifest(folder))); return "verified"
    except InvalidSignature:
        return "REFUSED"
print("as published:   ", check(MODEL, SIG, pub))
def tampered(change):
    T = tempfile.mkdtemp(); shutil.rmtree(T); shutil.copytree(MODEL, T); change(T); return T
def flip_bit(d):
    p = os.path.join(d, "weights.bin"); b = bytearray(open(p, "rb").read()); b[1000] ^= 1; open(p, "wb").write(b)
print("one bit flipped:", check(tampered(flip_bit), SIG, pub))
print("config changed: ", check(tampered(lambda d: open(os.path.join(d, "config.json"), "w").write('{"max_context": 100000}')), SIG, pub))
print("file added:     ", check(tampered(lambda d: open(os.path.join(d, "extra.py"), "w").write("print(1)")), SIG, pub))
print("wrong key:      ", check(MODEL, SIG, ed25519.Ed25519PrivateKey.generate().public_key()))
