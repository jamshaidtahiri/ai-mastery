"""Shared code for Stage 11 notebooks: Stage 10's drone workshop (s10_world_ref.py) plus the Stage 11 kit (s11_kit_ref.py), the same files the lesson numbers came from."""
import os
from lessons import s10common as K10
HERE = os.path.dirname(__file__)
SRC = open(os.path.join(HERE, "s11_kit_ref.py"), encoding="utf-8").read()
KIT_ONLY = SRC.split('"""', 2)[2].lstrip("\n").replace("from world import *\n", "")
KIT = K10.WORLD + "\n" + KIT_ONLY
