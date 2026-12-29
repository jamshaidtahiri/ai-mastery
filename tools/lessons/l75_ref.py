"""A Llama-type GGUF with random weights and the shape of a small real model, to time llama.cpp: speed does not depend on the values."""
import numpy as np, gguf, sys
d, layers, ff, h, ctx = 1024, 24, 2816, 16, 2048
CH = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
rng = np.random.default_rng(0)
w = gguf.GGUFWriter("rand-308m-f16.gguf", "llama")
w.add_name("course-random-308m"); w.add_context_length(ctx); w.add_embedding_length(d); w.add_block_count(layers)
w.add_feed_forward_length(ff); w.add_head_count(h); w.add_head_count_kv(h); w.add_rope_dimension_count(d // h)
w.add_layer_norm_rms_eps(1e-5); w.add_rope_freq_base(10000.0); w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
toks = ["<0x0A>" if c == "\n" else "\u2581" if c == " " else c for c in CH]
w.add_tokenizer_model("llama"); w.add_token_list(toks); w.add_token_scores([0.0] * len(toks))
w.add_token_types([gguf.TokenType.BYTE if c == "\n" else gguf.TokenType.NORMAL for c in CH])
w.add_unk_token_id(CH.index("?")); w.add_bos_token_id(0); w.add_eos_token_id(0); w.add_add_bos_token(False)
R = lambda *s: (rng.standard_normal(s, dtype=np.float32) * 0.02).astype(np.float16)
w.add_tensor("token_embd.weight", R(len(CH), d))
for l in range(layers):
    for n, s in (("attn_q", (d, d)), ("attn_k", (d, d)), ("attn_v", (d, d)), ("attn_output", (d, d)), ("ffn_gate", (ff, d)), ("ffn_up", (ff, d)), ("ffn_down", (d, ff))):
        w.add_tensor(f"blk.{l}.{n}.weight", R(*s))
    w.add_tensor(f"blk.{l}.attn_norm.weight", np.ones(d, np.float32)); w.add_tensor(f"blk.{l}.ffn_norm.weight", np.ones(d, np.float32))
w.add_tensor("output_norm.weight", np.ones(d, np.float32))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("weights", len(CH) * d + layers * (4 * d * d + 3 * d * ff))
"""Lesson 75, careful version: 5 rounds in shuffled order; generation and prompt speed, and memory read speed with 1 and 4 threads."""
import time, json, os, random, numpy as np, torch, llama_cpp
from llama_cpp import Llama
R = {"machine": "Intel Xeon 2.10 GHz, 4 cores", "files": {}, "rounds": 5}
x = torch.ones(100_000_000)                                              # 400 MB of 32-bit numbers
for th in (1, 4):
    torch.set_num_threads(th); v = []
    for r in range(9):
        t = time.perf_counter(); s = x.sum().item(); v.append(x.numel() * 4 / (time.perf_counter() - t) / 1e9)
    R[f"read_GBps_{th}"] = round(float(np.median(v[2:])), 1)
del x
jobs = [(n, th) for n in ("f16", "q8_0", "q4_k_m", "q4_0") for th in (1, 2, 4)] * 5; random.Random(75).shuffle(jobs)
res = {}
for name, th in jobs:
    f = f"rand-308m-{name}.gguf"
    m = Llama(model_path=f, n_ctx=512, n_batch=256, n_threads=th, n_threads_batch=th, verbose=False)
    ids = [int(q) for q in np.random.default_rng(0).integers(2, 64, 256)]
    m.reset(); t = time.perf_counter(); m.eval(ids); pp = 256 / (time.perf_counter() - t)
    m.reset(); m.eval(ids[:8]); tok = []
    for k in range(40):
        t = time.perf_counter(); m.eval([ids[k % 256]]); tok.append(time.perf_counter() - t)
    res.setdefault((name, th), []).append((1 / float(np.median(tok[8:])), pp)); del m
for (name, th), v in res.items():
    d = R["files"].setdefault(name, dict(bytes=os.path.getsize(f"rand-308m-{name}.gguf"), tg={}, pp={}, tg_range={}))
    tg = sorted(a for a, b in v); pp = sorted(b for a, b in v)
    d["tg"][th] = round(tg[2], 1); d["pp"][th] = round(pp[2], 1); d["tg_range"][th] = [round(tg[0], 1), round(tg[-1], 1)]
json.dump(R, open("r3.json", "w"), indent=1)
for n, d in R["files"].items(): print(n, d["bytes"], d["tg"], d["tg_range"], d["pp"])
print(R["read_GBps_1"], R["read_GBps_4"])
"""Lesson 75: how much memory llama.cpp really uses for the 308-million-weight model, by file type and context length."""
import json, sys, subprocess
code = '''
import resource, sys, numpy as np
from llama_cpp import Llama
f, ctx = sys.argv[1], int(sys.argv[2])
m = Llama(model_path=f, n_ctx=ctx, n_batch=256, n_threads=4, verbose=False, use_mmap=False)
m.eval([int(x) for x in np.random.default_rng(0).integers(2, 64, 64)])
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
'''
base = int(subprocess.run([sys.executable, "-c", "import resource, numpy, llama_cpp; print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)"], capture_output=True, text=True).stdout)
R = {"python_and_llama_cpp_kib": base, "runs": {}}
for name in ("f16", "q8_0", "q4_0"):
    for ctx in (512, 2048):
        out = subprocess.run([sys.executable, "-c", code, f"rand-308m-{name}.gguf", str(ctx)], capture_output=True, text=True).stdout.strip().split()[-1]
        R["runs"][f"{name} ctx {ctx}"] = int(out); print(name, ctx, int(out) / 1024, "MiB", flush=True)
json.dump(R, open("mem.json", "w"), indent=1); print(base / 1024)
