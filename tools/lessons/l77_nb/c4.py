# The fix: a weights-only format. This is the safetensors layout: 8 bytes of header length, a JSON header, then raw numbers.
def save_st(path, tensors, meta=None):
    header, data, off = {}, b"", 0
    for name, a in tensors.items():
        b = np.ascontiguousarray(a).tobytes()
        header[name] = {"dtype": {"float16": "F16", "float32": "F32"}[str(a.dtype)], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        data += b; off += len(b)
    if meta: header["__metadata__"] = meta
    h = json.dumps(header).encode(); h += b" " * (-len(h) % 8)
    open(path, "wb").write(struct.pack("<Q", len(h)) + h + data)
def load_st(path):
    raw = open(path, "rb").read(); n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n]); body = raw[8 + n:]; out = {}
    for name, d in header.items():
        if name == "__metadata__": continue
        a, b = d["data_offsets"]
        out[name] = np.frombuffer(body[a:b], dtype={"F16": np.float16, "F32": np.float32}[d["dtype"]]).reshape(d["shape"])
    return out
st = os.path.join(MODEL, "weights.safetensors"); save_st(st, {"w": W}, {"format": "course"})
back = load_st(st)
print("same weights:", np.array_equal(back["w"], W), "| file", os.path.getsize(st), "bytes | reading it parsed JSON and copied numbers, nothing else")
os.remove(st)
