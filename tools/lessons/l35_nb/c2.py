VTYPES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}   # GGUF value types
TTYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 6: ("Q5_0", 32, 22), 8: ("Q8_0", 32, 34)}   # name, numbers per block, bytes per block

def read_gguf(path):
    """Header, metadata and tensor table of a GGUF file, read field by field as the spec lays them out."""
    b = open(path, "rb").read(); p = 0
    def take(fmt):
        nonlocal p; v = struct.unpack_from(fmt, b, p)[0]; p += struct.calcsize(fmt); return v
    def string():
        nonlocal p; n = take("<Q"); s = b[p:p + n].decode(); p += n; return s
    def value(t):
        if t == 8: return string()
        if t == 9: at, n = take("<I"), take("<Q"); return [value(at) for _ in range(n)]
        return take(VTYPES[t])
    magic = b[:4]; p = 4
    version, n_tensors, n_kv = take("<I"), take("<Q"), take("<Q")
    meta = {}
    for _ in range(n_kv):
        k = string(); meta[k] = value(take("<I"))
    tensors = []
    for _ in range(n_tensors):
        name = string(); dims = [take("<Q") for _ in range(take("<I"))]; t = take("<I"); off = take("<Q")
        tensors.append((name, dims, t, off))
    data_start = -(-p // meta.get("general.alignment", 32)) * meta.get("general.alignment", 32)   # round up to the alignment
    return dict(magic=magic, version=version, meta=meta, tensors=tensors, data_start=data_start, raw=b)

G = read_gguf("data/charlm-q4_0.gguf")
print(G["magic"], "version", G["version"], "|", len(G["meta"]), "metadata entries |", len(G["tensors"]), "tensors | data starts at byte", G["data_start"])
for k in ("general.architecture", "llama.block_count", "llama.embedding_length", "llama.attention.head_count", "llama.context_length"):
    print(f"  {k:32s} {G['meta'][k]}")
print("  tokens:", G["meta"]["tokenizer.ggml.tokens"][:8], "...")
for name, dims, t, off in G["tensors"][:6]:
    print(f"  {name:24s} {str(dims):12s} {TTYPES[t][0]:5s} at byte {G['data_start'] + off}")
