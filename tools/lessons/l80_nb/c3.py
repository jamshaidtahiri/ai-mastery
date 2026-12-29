# A Merkle tree (RFC 6962 hashing): prove one entry is in the log with about log2(n) hashes, without the rest of the log.
def lh(d): return hashlib.sha256(b"\x00" + d).digest()          # a leaf
def nh(a, b): return hashlib.sha256(b"\x01" + a + b).digest()   # a node: different first byte, so a leaf can never pass as a node
def split(n): return 1 << (n - 1).bit_length() - 1              # largest power of two below n
def mth(leaves):
    if len(leaves) == 1: return lh(leaves[0])
    k = split(len(leaves)); return nh(mth(leaves[:k]), mth(leaves[k:]))
def check(leaf, proof, root):
    h = lh(leaf)
    for side, s in proof: h = nh(h, s) if side == "R" else nh(s, h)
    return h == root
four = [b"A", b"B", b"C", b"D"]
root = mth(four)
proof_C = [("R", lh(b"D")), ("L", nh(lh(b"A"), lh(b"B")))]       # C's sibling D, then the left half A+B
print("root", root.hex()[:16], "| C is in the log:", check(b"C", proof_C, root), "| a changed C:", check(b"c", proof_C, root))
