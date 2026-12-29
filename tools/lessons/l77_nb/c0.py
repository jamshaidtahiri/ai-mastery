import sys
if sys.platform == "emscripten":          # JupyterLite: Python compiled to WebAssembly
    import piplite
    await piplite.install(["cryptography"])
import os, json, hashlib, tempfile, shutil, pickle, pickletools, io, struct
import numpy as np
import cryptography
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives import serialization
from cryptography.exceptions import InvalidSignature
print("NumPy", np.__version__, "| cryptography", cryptography.__version__)
