import os, struct, urllib.request, time, numpy as np
RAW = "https://raw.githubusercontent.com/jamshaidtahiri/ai-mastery/main/notebooks/"
for f in ("data/charlm-q8_0.gguf", "data/charlm-q4_0.gguf"):
    if not os.path.exists(f):                         # Colab or a copy without the data folder: fetch once
        os.makedirs("data", exist_ok=True); urllib.request.urlretrieve(RAW + f, f)
for f in ("data/charlm-q8_0.gguf", "data/charlm-q4_0.gguf"):
    print(f, os.path.getsize(f), "bytes")
