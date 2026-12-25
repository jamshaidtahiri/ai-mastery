"""Shared code for Stage 9 notebooks: the course corpus loader and the retrieval kit, cut from s9_rk_ref.py
(the same code that produced the lesson numbers, /home/user/s9/rk.py)."""
import os, re, inspect
HERE = os.path.dirname(__file__)
SRC = open(os.path.join(HERE, "s9_rk_ref.py"), encoding="utf-8").read()
def part(start, end=None):
    """Text of s9_rk_ref.py from the line starting with `start` up to (not including) the line starting with `end`."""
    i = SRC.index(start); j = SRC.index(end, i) if end else len(SRC); return SRC[i:j].rstrip() + "\n"
LOAD = '''import os, re, json, math, time, urllib.request, numpy as np
from collections import Counter
BASE = "https://raw.githubusercontent.com/jamshaidtahiri/ai-mastery/main/notebooks/data/"
os.makedirs("data", exist_ok=True)
def get(name):
    """Read one of the course's data files; in the browser lab it is already here, elsewhere it is downloaded once."""
    if not os.path.exists("data/" + name): urllib.request.urlretrieve(BASE + name, "data/" + name)
    return json.load(open("data/" + name, encoding="utf-8"))
D = get("course-docs.json")          # Lessons 1 to 50 of this course as plain text (headings marked with ##)
Q = get("course-questions.json")     # 60 questions written by hand, each with the lesson and the words that answer it
D_by = {d["id"]: d for d in D}
print(len(D), "lessons,", sum(len(d["text"].split()) for d in D), "words;", len(Q), "questions")
'''
TOKENS = part("STOP =", "# ---------- chunkers")
CHUNKERS = part("def words_with_pos", "# ---------- BM25")
BM25 = part("class BM25", "# ---------- TF-IDF")
TFIDF = part("class TfIdf", "# ---------- fusion")
FUSION = part("def rrf", "def evaluate")
EVAL = part("def evaluate")
