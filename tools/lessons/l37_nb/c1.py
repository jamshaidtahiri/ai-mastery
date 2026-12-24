import os, json, base64, struct, time, urllib.request, numpy as np
BASE = "https://raw.githubusercontent.com/jamshaidtahiri/ai-mastery/main/notebooks/data/"
os.makedirs("data", exist_ok=True)
for f in ["reader-clean.bin", "reader-noise.bin", "ocr-lab-pics.json"]:
    if not os.path.exists("data/" + f): urllib.request.urlretrieve(BASE + f, "data/" + f)
def load_reader(path):
    """The course's reader file: 'VLM2', a JSON header, then float16 tensors."""
    raw = open(path, "rb").read(); hl = struct.unpack("<I", raw[4:8])[0]; H = json.loads(raw[8:8 + hl]); base = 8 + hl
    W = {t["name"]: np.frombuffer(raw, np.float16, int(np.prod(t["shape"])), base + t["off"]).astype(np.float32).reshape(t["shape"]) for t in H["tensors"]}
    return W, H["cfg"], H["chars"]
CLEAN, NOISY = load_reader("data/reader-clean.bin"), load_reader("data/reader-noise.bin")
D = json.load(open("data/ocr-lab-pics.json"))
PICS = np.stack([np.frombuffer(base64.b64decode(p), np.uint8).reshape(32, 128) / 255 for p in D["pics"]]).astype(np.float32)
TEXTS = D["texts"]
print(len(PICS), "pictures of", PICS.shape[1:], "| first labels:", TEXTS[:5])
print("reader weights:", sum(v.size for v in CLEAN[0].values()))
