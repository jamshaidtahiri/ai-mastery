# llama.cpp on a model with random weights (the text is nonsense; the speed is real). Colab or your own computer:
# pip install llama-cpp-python gguf
try:
    import gguf, llama_cpp, ctypes, os
    from llama_cpp import Llama
except ImportError:
    llama_cpp = None; print("Skipped: needs llama-cpp-python and gguf, so run this cell in Colab.")
if llama_cpp is not None:
    d, layers, ff, h = 768, 12, 2048, 12; CH = "\n abcdefghijklmnopqrstuvwxyz"
    rng = np.random.default_rng(0); w = gguf.GGUFWriter("rand-f16.gguf", "llama")
    w.add_context_length(1024); w.add_embedding_length(d); w.add_block_count(layers); w.add_feed_forward_length(ff)
    w.add_head_count(h); w.add_head_count_kv(h); w.add_rope_dimension_count(d // h); w.add_layer_norm_rms_eps(1e-5); w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    toks = ["<0x0A>" if c == "\n" else "\u2581" if c == " " else c for c in CH]
    w.add_tokenizer_model("llama"); w.add_token_list(toks); w.add_token_scores([0.0] * len(toks))
    w.add_token_types([gguf.TokenType.BYTE if c == "\n" else gguf.TokenType.NORMAL for c in CH]); w.add_bos_token_id(0); w.add_eos_token_id(0)
    R = lambda *s: (rng.standard_normal(s, dtype=np.float32) * 0.02).astype(np.float16)
    w.add_tensor("token_embd.weight", R(len(CH), d))
    for l in range(layers):
        for n, s in (("attn_q", (d, d)), ("attn_k", (d, d)), ("attn_v", (d, d)), ("attn_output", (d, d)), ("ffn_gate", (ff, d)), ("ffn_up", (ff, d)), ("ffn_down", (d, ff))):
            w.add_tensor(f"blk.{l}.{n}.weight", R(*s))
        w.add_tensor(f"blk.{l}.attn_norm.weight", np.ones(d, np.float32)); w.add_tensor(f"blk.{l}.ffn_norm.weight", np.ones(d, np.float32))
    w.add_tensor("output_norm.weight", np.ones(d, np.float32)); w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    p = llama_cpp.llama_model_quantize_default_params(); p.ftype = llama_cpp.LLAMA_FTYPE_MOSTLY_Q4_0
    llama_cpp.llama_model_quantize(b"rand-f16.gguf", b"rand-q4_0.gguf", ctypes.byref(p))
    for f in ("rand-f16.gguf", "rand-q4_0.gguf"):
        m = Llama(model_path=f, n_ctx=256, n_threads=os.cpu_count(), verbose=False); m.eval([2, 3, 4, 5]); t = []
        for k in range(30):
            s = time.perf_counter(); m.eval([k % 20 + 2]); t.append(time.perf_counter() - s)
        tg = 1 / float(np.median(t[5:])); mb = os.path.getsize(f) / 1e6
        print(f"{f}: {mb:.0f} MB, {tg:.0f} tokens/s, so about {mb * tg / 1000:.1f} GB read a second")
