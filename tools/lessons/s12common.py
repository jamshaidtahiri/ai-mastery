"""Shared code for Stage 12 notebooks: the Stage 11 notebook kit (workshop + Stage 11 kit) plus the Stage 12 kit (s12_kit_ref.py), the same files the lesson numbers came from."""
import os
from lessons import s11common as K11
HERE = os.path.dirname(__file__)
SRC = open(os.path.join(HERE, "s12_kit_ref.py"), encoding="utf-8").read()
KIT_ONLY = SRC.split('"""', 2)[2].lstrip("\n").replace("from s11kit import *\n", "")
KIT = K11.KIT + "\n" + KIT_ONLY
