# llama.cpp's own quantiser, on Colab or your own computer: pip install llama-cpp-python gguf
try:
    import ctypes, llama_cpp, gguf
except ImportError:
    llama_cpp = None; print("Skipped: needs llama-cpp-python and gguf (pip install llama-cpp-python gguf), so run this cell in Colab.")
if llama_cpp is not None:
    RAW = "https://raw.githubusercontent.com/jamshaidtahiri/ai-mastery/main/notebooks/"
    for f in ("data/charlm-q8_0.gguf",):
        if not os.path.exists(f): urllib.request.urlretrieve(RAW + f, f)
    def types(path):
        c = {}
        for t in gguf.GGUFReader(path).tensors:
            if t.name.startswith("blk."): c[t.tensor_type.name] = c.get(t.tensor_type.name, 0) + 1
        return c
    p = llama_cpp.llama_model_quantize_default_params(); p.ftype = llama_cpp.LLAMA_FTYPE_MOSTLY_Q2_K; p.allow_requantize = True
    llama_cpp.llama_model_quantize(b"data/charlm-q8_0.gguf", b"data/charlm-asked-q2_k.gguf", ctypes.byref(p))
    print("asked for Q2_K, got:", types("data/charlm-asked-q2_k.gguf"), os.path.getsize("data/charlm-asked-q2_k.gguf"), "bytes")
    print("rows of 128 or 344 numbers do not divide by 256, so llama.cpp fell back to other types")
