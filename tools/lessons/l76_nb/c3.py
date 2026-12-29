# a hash-locked requirements file: every package pinned to one version and one file hash
LOCK = """gguf==0.19.0 --hash=sha256:70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd
numpy==2.3.5 --hash=sha256:11e06aa0af8c0f05104d56450d6093ee639e15f24ecf62d417329d06e522e017
requests==2.34.2 --hash=sha256:2a0d60c172f83ac6ab31e4554906c0f3b3588d37b5cb939b1c061f4907e278e0"""
def parse_lock(text):
    out = {}
    for line in text.strip().splitlines():
        spec, h = line.split(" --hash=sha256:"); name, ver = spec.split("==")
        out[name] = dict(version=ver, sha256=h)
    return out
L = parse_lock(LOCK); print(L["gguf"])
print("asked for 3 packages; the bundle in the lesson held 12, because gguf needs requests, and requests needs four more")
