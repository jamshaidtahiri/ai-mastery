"""Shared code for Stage 13 notebooks: Stage 9's corpus loader and search kit, plus the Stage 13 kit (s13_kit_ref.py, the same code the
lesson numbers came from): chunks, search, and an extractive answerer that cites the chunk each sentence came from."""
import os
from lessons import s9common as K9
HERE = os.path.dirname(__file__)
ANSWER = open(os.path.join(HERE, "s13_kit_ref.py"), encoding="utf-8").read().split('"""', 2)[2].lstrip("\n")
UNANS = 'U = get("course-unanswerable.json")   # 30 questions whose answer is not in Lessons 1 to 50, written for Stage 13\n'
KIT = (K9.LOAD + UNANS + "\n" + K9.TOKENS + "\n" + K9.CHUNKERS + "\n" + K9.BM25 + "\n" + K9.TFIDF + "\n" + K9.FUSION + "\n" + ANSWER +
       '\nprint(len(C), "chunks; BM25 and TF-IDF ready;", len(U), "unanswerable questions")\n')
