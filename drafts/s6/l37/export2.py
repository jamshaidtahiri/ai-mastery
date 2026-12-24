"""Export both readers as float16 (half the download), and check that rounding the weights changes no reading."""
import json, struct, sys, torch, numpy as np
sys.argv = ["x"]; from vlm import VLM, read, evaluate; from data import CHARS, make
Xte, Tte = make(1000, 2); Xn, Tn = make(1000, 2, noise=0.2); out = {}
for name, path in (("clean", "vlm_cnn.pt"), ("noise", "vlm_cnn_noise.pt")):
    st = torch.load(path)["state"]; hdr = {"cfg": dict(d=96, h=4, ff=192, layers=3), "chars": CHARS, "dtype": "f16", "tensors": []}; blob = bytearray()
    st16 = {}
    for k, v in st.items():
        if k == "mask": st16[k] = v; continue
        a = v.float().numpy().astype(np.float16); st16[k] = torch.tensor(a.astype(np.float32))
        hdr["tensors"].append(dict(name=k, shape=list(a.shape), off=len(blob))); blob += a.tobytes(); blob += b"\0" * ((-len(blob)) % 4)
    h = json.dumps(hdr, separators=(",", ":")).encode(); h += b" " * ((-len(h)) % 4)
    open(f"reader-{name}.bin", "wb").write(b"VLM2" + struct.pack("<I", len(h)) + h + bytes(blob))
    m32 = VLM(enc="cnn"); m32.load_state_dict(st); m16 = VLM(enc="cnn"); m16.load_state_dict(st16)
    a, b = read(m32, torch.tensor(Xte)), read(m16, torch.tensor(Xte)); c, d = read(m32, torch.tensor(Xn)), read(m16, torch.tensor(Xn))
    out[name] = dict(bytes=8 + len(h) + len(blob), same_clean=sum(x == y for x, y in zip(a, b)), same_noise=sum(x == y for x, y in zip(c, d)),
                     f16_clean=evaluate(m16, Xte, Tte)[0], f16_noise02=evaluate(m16, Xn, Tn)[0])
print(json.dumps(out, indent=1)); json.dump(out, open("export2.json", "w"), indent=1)
