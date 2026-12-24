import json, struct, torch, numpy as np
st = torch.load("ddpm.pt")["state"]; names = {"lab.weight": "lab", "net.0.weight": "w0", "net.0.bias": "b0", "net.2.weight": "w1", "net.2.bias": "b1",
 "net.4.weight": "w2", "net.4.bias": "b2", "net.6.weight": "w3", "net.6.bias": "b3"}
hdr = {"tensors": []}; blob = bytearray()
for k, n in names.items():
    a = st[k].float().numpy().astype(np.float32); hdr["tensors"].append(dict(name=n, shape=list(a.shape), off=len(blob))); blob += a.tobytes()
h = json.dumps(hdr, separators=(",", ":")).encode(); h += b" " * ((-len(h)) % 4)
open("ddpm-digits.bin", "wb").write(b"DDP1" + struct.pack("<I", len(h)) + h + bytes(blob)); print("bytes", 8 + len(h) + len(blob), "weights", sum(v.numel() for v in st.values()))
