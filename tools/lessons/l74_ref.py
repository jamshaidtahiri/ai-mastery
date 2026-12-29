"""Lesson 74 experiment: round-to-nearest, GPTQ and AWQ on the course's own character model (Lesson 32), all linear layers,
asymmetric groups of 32 along the input; then llama.cpp's own quantiser and its 8-bit and 4-bit key-value cache."""
import sys, json, time, copy, math, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, "/home/user/s6/l32"); from charlm import CharLM
torch.manual_seed(0); torch.set_num_threads(4)
ck = torch.load("/home/user/s6/l32/ck_2500.pt"); cfg, chars = ck["cfg"], ck["chars"]; stoi = {c: i for i, c in enumerate(chars)}
text = open("/home/user/s6/l32data/input.txt").read(); data = torch.tensor([stoi[c] for c in text])
tr, va = data[:int(0.9 * len(data))], data[int(0.9 * len(data)):]
def load(st):
    m = CharLM(len(chars), cfg["d"], cfg["h"], cfg["ff"], cfg["layers"], cfg["ctx"]); m.load_state_dict(st); return m.eval()
@torch.no_grad()
def val_loss(net, k=60, B=32, T=128):
    g = torch.Generator().manual_seed(123); L = []
    for _ in range(k):
        i = torch.randint(len(va) - T - 1, (B,), generator=g)
        x = torch.stack([va[j:j + T] for j in i]); y = torch.stack([va[j + 1:j + T + 1] for j in i])
        L.append(F.cross_entropy(net(x).flatten(0, 1), y.flatten()).item())
    return sum(L) / len(L)
g = torch.Generator().manual_seed(7); ci = torch.randint(len(tr) - 129, (128,), generator=g)
CAL = torch.stack([tr[j:j + 128] for j in ci])               # 128 calibration sequences from the training part
LIN = ["q", "k", "v", "o", "gate", "up", "down"]
def qgroup(w, bits, gs=32):
    """Asymmetric round-to-nearest, one scale and zero point for each group of gs inputs in each row."""
    out = torch.empty_like(w); n = 2 ** bits - 1
    for a in range(0, w.shape[1], gs):
        x = w[:, a:a + gs]; lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
        s = (hi - lo).clamp(min=1e-8) / n; z = torch.round(-lo / s)
        out[:, a:a + gs] = (torch.clamp(torch.round(x / s) + z, 0, n) - z) * s
    return out
def inputs_of(net, blk, name):
    """The inputs that one linear layer sees on the calibration set."""
    got = []
    h = getattr(net.blocks[blk], name).register_forward_hook(lambda m, i, o: got.append(i[0].reshape(-1, i[0].shape[-1])))
    with torch.no_grad(): net(CAL)
    h.remove(); return torch.cat(got)
def gptq(w, X, bits, gs=32, damp=0.01):
    """GPTQ (Frantar et al., 2022): quantise one input column at a time and spread its error over the columns not yet quantised,
    weighted by the inverse Hessian H = X^T X of the layer's inputs. Plain version, no lazy batches."""
    W = w.clone().double(); H = (X.double().T @ X.double()) / X.shape[0]
    dead = torch.diag(H) == 0; H[dead, dead] = 1; W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(H.shape[0], dtype=H.dtype)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W); n = 2 ** bits - 1
    for i in range(W.shape[1]):
        if i % gs == 0:
            x = W[:, i:i + gs]; lo, hi = x.amin(1), x.amax(1); s = (hi - lo).clamp(min=1e-8) / n; z = torch.round(-lo / s)
        q = (torch.clamp(torch.round(W[:, i] / s) + z, 0, n) - z) * s
        Q[:, i] = q; err = (W[:, i] - q) / Hinv[i, i]
        W[:, i + 1:] -= err[:, None] * Hinv[i, i + 1:][None, :]
    return Q.float()
def awq(w, X, bits, gs=32, grid=20):
    """AWQ (Lin et al., 2023): scale each input channel by (mean |activation|)^alpha before quantising, divide the input by the
    same scale, and pick alpha on the calibration inputs. Returns the equivalent weight W' = Q(W * s) / s."""
    a = X.abs().mean(0); Y = X @ w.T; best = (None, float("inf"), None)
    for k in range(grid + 1):
        al = k / grid; s = a.clamp(min=1e-5) ** al; s = s / (s.max() * s.min()).sqrt()
        Wq = qgroup(w * s, bits, gs) / s; e = ((X @ Wq.T - Y) ** 2).mean().item()
        if e < best[1]: best = (Wq, e, al)
    return best[0], best[2]
def quantise(method, bits, gs=32):
    net = load(copy.deepcopy(ck["state"])); alphas = []
    for b in range(cfg["layers"]):                           # block by block, so later layers see the already-quantised earlier ones
        Xs = {n: inputs_of(net, b, n) for n in LIN}
        for n in LIN:
            lin = getattr(net.blocks[b], n); w = lin.weight.data
            if method == "rtn": lin.weight.data = qgroup(w, bits, gs)
            elif method == "gptq": lin.weight.data = gptq(w, Xs[n], bits, gs)
            elif method == "awq": wq, al = awq(w, Xs[n], bits, gs); lin.weight.data = wq; alphas.append(al)
    return net, alphas
R = {"model": dict(weights=sum(v.numel() for k, v in ck["state"].items() if k not in ("cos", "sin")),
                   linear=sum(getattr(CharLM(65).blocks[0], n).weight.numel() for n in LIN) * cfg["layers"]), "cal_seqs": 128}
R["f32"] = round(val_loss(load(ck["state"])), 4); R["runs"] = {}
for bits in (8, 4, 3, 2):
    for m in ("rtn", "gptq", "awq"):
        t = time.perf_counter(); net, al = quantise(m, bits); dt = time.perf_counter() - t
        R["runs"][f"{m}-{bits}"] = dict(loss=round(val_loss(net), 4), seconds=round(dt, 2), alpha=(round(float(np.mean(al)), 3) if al else None))
        print(m, bits, R["runs"][f"{m}-{bits}"], flush=True)
for gs in (16, 64, 128):
    net, _ = quantise("rtn", 3, gs); R["runs"][f"rtn-3-g{gs}"] = dict(loss=round(val_loss(net), 4))
    net, _ = quantise("gptq", 3, gs); R["runs"][f"gptq-3-g{gs}"] = dict(loss=round(val_loss(net), 4))
print(json.dumps(R, indent=1)); json.dump(R, open("r_torch.json", "w"), indent=1)
"""Lesson 74, llama.cpp half: the same model quantised by llama.cpp's own quantiser, what types its tensors really got, the
validation loss of each file, and the 8-bit and 4-bit key-value cache."""
import json, time, os, ctypes, numpy as np, llama_cpp, gguf
from llama_cpp import Llama
CH = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"; S = {c: i for i, c in enumerate(CH)}
text = open("/home/user/s6/l32data/input.txt").read(); val = text[int(0.9 * len(text)):]; ids = np.array([S[c] for c in val])
def lsm(x): x = x - x.max(-1, keepdims=True); return x - np.log(np.exp(x).sum(-1, keepdims=True))
def loss(path, **kw):
    m = Llama(model_path=path, n_ctx=128, n_batch=128, n_threads=4, verbose=False, logits_all=True, **kw); L = []
    for s in np.linspace(0, len(ids) - 130, 60).astype(int):
        m.reset(); m.eval(ids[s:s + 128].tolist()); lp = lsm(np.array(m.scores[:128])); L.append(-lp[np.arange(127), ids[s + 1:s + 128]].mean())
    return round(float(np.mean(L)), 4)
FT = {"Q8_0": llama_cpp.LLAMA_FTYPE_MOSTLY_Q8_0, "Q4_0": llama_cpp.LLAMA_FTYPE_MOSTLY_Q4_0, "Q4_K_M": llama_cpp.LLAMA_FTYPE_MOSTLY_Q4_K_M,
      "Q3_K_M": llama_cpp.LLAMA_FTYPE_MOSTLY_Q3_K_M, "Q2_K": llama_cpp.LLAMA_FTYPE_MOSTLY_Q2_K}
R = {"files": {}}
def types(path):
    r = gguf.GGUFReader(path); c = {}
    for t in r.tensors:
        if t.name.startswith("blk."): c[t.tensor_type.name] = c.get(t.tensor_type.name, 0) + 1
    return c
R["files"]["F16"] = dict(bytes=os.path.getsize("charlm-f16.gguf"), types=types("charlm-f16.gguf"), loss=loss("charlm-f16.gguf"))
for name, ft in FT.items():
    out = f"charlm-{name.lower()}.gguf"; p = llama_cpp.llama_model_quantize_default_params(); p.ftype = ft; p.nthread = 4
    t = time.perf_counter(); rc = llama_cpp.llama_model_quantize(b"charlm-f16.gguf", out.encode(), ctypes.byref(p)); dt = time.perf_counter() - t
    R["files"][name] = dict(rc=rc, bytes=os.path.getsize(out), types=types(out), loss=loss(out), seconds=round(dt, 3))
    print(name, R["files"][name], flush=True)
# key-value cache: keys and values stored at 16, 8 or 4 bits (flash attention is needed for a quantised value cache)
KV = {"f16": dict(), "q8_0": dict(type_k=llama_cpp.GGML_TYPE_Q8_0, type_v=llama_cpp.GGML_TYPE_Q8_0, flash_attn=True),
      "q4_0": dict(type_k=llama_cpp.GGML_TYPE_Q4_0, type_v=llama_cpp.GGML_TYPE_Q4_0, flash_attn=True),
      "k q8_0, v q4_0": dict(type_k=llama_cpp.GGML_TYPE_Q8_0, type_v=llama_cpp.GGML_TYPE_Q4_0, flash_attn=True)}
R["kv"] = {k: loss("charlm-f16.gguf", **v) for k, v in KV.items()}
# bytes of keys and values for one token: layers x (keys + values) x width x bytes a number
BPN = {"f16": 2, "q8_0": 34 / 32, "q4_0": 18 / 32}
R["kv_bytes_token"] = {k: 4 * 2 * 128 * BPN[k] for k in BPN}
# a real small model, for scale: Qwen3-0.6B keeps 112 KiB a token at 16 bits (Lesson 35); 8 and 4 bits by the same ratios
R["qwen_kib_token"] = {k: round(112 * BPN[k] / 2, 1) for k in BPN}
print(json.dumps(R, indent=1)); json.dump(R, open("r_lcpp.json", "w"), indent=1)
import sys, json, torch; sys.path.insert(0, "/home/user/s12/l74"); sys.argv = ["x"]
exec(open("exp.py").read().split("R = {")[0])
net = load(ck["state"]); out = {}
for n in LIN:
    X = inputs_of(net, 1, n); a = X.abs().mean(0); out[n] = round(float(a.max() / a.median()), 1)
json.dump(out, open("outliers.json", "w")); print(out)
