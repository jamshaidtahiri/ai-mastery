"""Stage 1 project · A tiny search by hand. Reference run on the course machine (NumPy), Dec 24 2026:
73 stemmed words; word counts without stemming: right note first for 4 of 6 questions, MRR 0.806; with the
small stemmer: 5 of 6, MRR 0.917; with idf weights as well: 5 of 6, MRR 0.917 (scores change, winners do not).
The miss: 'what to do after flying in rain' ranks the chain note (shares 'rain') above the wet-flight note,
because 'flying' and 'flight' are different words to a counter."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import project_steps

L1, L2, L6 = "../../lessons/01-vectors/", "../../lessons/02-matrices/", "../../lessons/06-information/"

S = []
S.append(dict(id="brief", toc="The brief", h2="What you will build", body=f'''
  <p>A search box for ten short maintenance notes, written from scratch in NumPy. You type a question, it ranks the notes by the <a href="{L1}#cos">cosine</a> of their word counts, and it shows you which words decided the order.</p>
  <p>This is the oldest idea in search, and it is still inside every retrieval system: turn text into vectors, compare them with a dot product. In Stage 9 the word counts become learned embeddings and the ten notes become your own documents, and in Stage 13 this is the first stage of agentRAG.</p>
  <ul>
   <li><b>Time:</b> an hour or two. Optional, with no marks: the checks in the notebook only tell you whether a step works.</li>
   <li><b>Uses:</b> vectors and cosine (Lesson 1), matrix times vector (Lesson 2), surprise and information (Lesson 6).</li>
   <li><b>Runs:</b> in your browser, in Colab or offline. NumPy only; the ten notes are in the notebook.</li>
  </ul>
'''))
S.append(dict(id="steps", toc="The steps", h2="The steps", body='''
  <ol>
   <li><b>Words:</b> turn a note into a list of lower-case words, without small words like “the”.</li>
   <li><b>Counts:</b> build the vocabulary and a 10-row table of word counts, one row per note.</li>
   <li><b>Rank:</b> score every note against a question in one matrix-times-vector step, and return the best three.</li>
   <li><b>Explain:</b> split the top score into one share per word, so you can see why that note won.</li>
   <li><b>Measure:</b> six questions with a known right note; count how often it comes first, and the mean reciprocal rank.</li>
   <li><b>Improve:</b> a tiny stemmer (“storage” and “store” become one word) and rare-word weights; measure again.</li>
  </ol>
  <p>Each step in the notebook has a cell to fill in, a check that says “Right” or “Not yet” with a hint, and a folded answer.</p>
'''))
S.append(dict(id="done", toc="Done when", h2="You are done when", body='''
  <ul>
   <li><code>search("my drone shakes in the air")</code> puts the note about loose motor screws first.</li>
   <li>You can say which two words gave that note most of its score.</li>
   <li>You have a small table: right-first count and mean reciprocal rank, before and after your improvements.</li>
  </ul>
  <h3>What the reference solution got</h3>
  <p>On the course machine, plain word counts put the right note first for 4 of the 6 questions (mean reciprocal rank 0.81). The stemmer fixed one: “store” now meets “storage”, so 5 of 6, and the one miss comes second (0.92). Rare-word weights changed the scores but not the winners; with ten notes there is too little to count. The miss that remains is the useful one: “flying in rain” finds the chain note, which shares “rain”, before the wet-flight note, because to a counter “flying” and “flight” have nothing in common. Learned embeddings in Stage 9 fix exactly this.</p>
'''))
S.append(dict(id="further", toc="Take it further", h2="Take it further", body='''
  <ul>
   <li>Replace the ten notes with twenty of your own, and write five questions you would really ask.</li>
   <li>Try a two-word window (“chain oil” as one feature). Does it help or just grow the table?</li>
   <li>Time <code>search</code> on 10,000 random notes. The cost is one matrix times a vector, so it grows in a straight line.</li>
  </ul>
'''))

ROUTE = [("The brief", "What you build and what it reuses", ["brief"]),
         ("Build it", "Six steps, in the notebook", ["steps", "code"]),
         ("Check it", "Done when, and the reference result", ["done", "further"])]

NOTES = '''import re
import numpy as np

NOTES = [
    "Charge the drone battery to storage level, about 3.8 volts per cell, before putting it away for a month.",
    "If a propeller is chipped or cracked, replace it before the next flight; a bad propeller shakes the frame.",
    "Calibrate the compass away from steel and cars, and again after moving to a new city.",
    "The motorbike chain needs oil every 500 km and more often after rain.",
    "Check tyre pressure when the tyres are cold, in the morning before riding.",
    "Clean the camera lens with a soft cloth; a smudged lens makes the video blurry.",
    "A swollen battery must never be charged; put it in a fire-safe bag and recycle it.",
    "Loose motor screws make the drone shake and drift in the air; tighten them with thread lock.",
    "Update the flight controller firmware only on a full battery and with the propellers removed.",
    "Rain and dust get into the motors; dry them and spin them by hand after a wet flight.",
]
STOP = set("a an and the to of in on it is be or for with if after before by its them this that when only every more often away again about must never next new what do how should i my".split())

# Six questions, each with the number of the note that answers it (counting from 0)
QUESTIONS = [("my drone shakes in the air", 7), ("how should I store a battery", 0), ("oil for the chain", 3),
             ("the video looks blurry", 5), ("what to do after flying in rain", 9), ("the battery looks swollen", 6)]
print(len(NOTES), "notes,", len(QUESTIONS), "questions")'''

STEPS = [
("words",
 "Complete `words`: lower-case the text, keep runs of letters (`re.findall(r\"[a-z]+\", ...)`), and drop the words in `STOP`.",
'''def words(text):
    found = re.findall(r"[a-z]+", text.lower())
    return ...                       # the words of found that are not in STOP

print(words(NOTES[7]))''',
'''try:
    a = words(NOTES[7]); b = words("The Drone, the DRONE!")
    if a == ["loose", "motor", "screws", "make", "drone", "shake", "drift", "air", "tighten", "thread", "lock"] and b == ["drone", "drone"]:
        print("Right: 11 words, and case and punctuation no longer matter.")
    else:
        print(f"Not yet: got {a}. Return [w for w in found if w not in STOP].")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with [w for w in found if w not in STOP].")''',
'''def words(text):
    found = re.findall(r"[a-z]+", text.lower())
    return [w for w in found if w not in STOP]'''),
("counts",
 "Build `VOCAB` (every word of every note, sorted) and `count_vector(text)`, a NumPy array with how often each vocabulary word appears. Then stack one row per note into `D`.",
'''def count_vector(text):
    v = np.zeros(len(VOCAB))
    for w in words(text):
        if w in POS:
            ...                      # add 1 at this word's position
    return v

VOCAB = sorted({w for note in NOTES for w in words(note)})
POS = {w: i for i, w in enumerate(VOCAB)}
D = np.array([count_vector(note) for note in NOTES])
print(D.shape)''',
'''try:
    v = count_vector("drone drone screws xylophone")
    if D.shape == (10, len(VOCAB)) and v[POS["drone"]] == 2 and v[POS["screws"]] == 1 and v.sum() == 3:
        print(f"Right: a {D.shape[0]} x {D.shape[1]} table. Words the notes never use, like 'xylophone', are simply not counted.")
    else:
        print(f"Not yet: the vector for 'drone drone screws xylophone' sums to {v.sum()}, expected 3. Use v[POS[w]] += 1.")
except (TypeError, ValueError, KeyError):
    print("Not yet: run the cell above first, and replace the ... with v[POS[w]] += 1.")''',
'''def count_vector(text):
    v = np.zeros(len(VOCAB))
    for w in words(text):
        if w in POS:
            v[POS[w]] += 1
    return v

VOCAB = sorted({w for note in NOTES for w in words(note)})
POS = {w: i for i, w in enumerate(VOCAB)}
D = np.array([count_vector(note) for note in NOTES])'''),
("rank",
 "Complete `search`: the cosine of the question's vector with every row of the table at once, then the indices of the k best. `M @ q` gives all ten dot products in one step.",
'''def search(question, k=3, M=None):
    M = D if M is None else M
    q = count_vector(question)
    scores = ...                     # M @ q divided by (length of each row) times (length of q)
    best = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), round(float(scores[i]), 3)) for i in best]

print(search("my drone shakes in the air"))''',
'''try:
    r = search("my drone shakes in the air"); z = search("xylophone", 1)
    if r[0][0] == 7 and abs(r[0][1] - 0.348) < 0.002:
        print(f"Right: the loose-screws note first, cosine {r[0][1]}. The second and third are far behind; they share only one word each.")
    else:
        print(f"Not yet: got {r}. scores = M @ q / (np.linalg.norm(M, axis=1) * np.linalg.norm(q) + 1e-12); the small number avoids dividing by zero.")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first. scores = M @ q / (np.linalg.norm(M, axis=1) * np.linalg.norm(q) + 1e-12).")''',
'''def search(question, k=3, M=None):
    M = D if M is None else M
    q = count_vector(question)
    scores = M @ q / (np.linalg.norm(M, axis=1) * np.linalg.norm(q) + 1e-12)
    best = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), round(float(scores[i]), 3)) for i in best]'''),
("explain",
 "A cosine is a sum over words, so it splits into one share per word: q[w] × d[w] / (|q| |d|). Complete `shares` and print the words that won note 7 its place.",
'''def shares(question, note_index, M=None):
    M = D if M is None else M
    q, d = count_vector(question), M[note_index]
    part = ...                       # q times d, word by word, divided by |q| |d|
    return {VOCAB[i]: round(float(part[i]), 3) for i in np.nonzero(part)[0]}

print(shares("my drone shakes in the air", 7))''',
'''try:
    s = shares("my drone shakes in the air", 7)
    if set(s) == {"drone", "air"} and abs(sum(s.values()) - 0.348) < 0.002:
        print(f"Right: {s}. Only 'drone' and 'air' count; 'shakes' missed 'shake' by one letter. Step 6 fixes that.")
    else:
        print(f"Not yet: got {s}. part = q * d / (np.linalg.norm(q) * np.linalg.norm(d)).")
except (TypeError, ValueError, IndexError, ZeroDivisionError):
    print("Not yet: run the cell above first, and replace the ... with q * d / (np.linalg.norm(q) * np.linalg.norm(d)).")''',
'''def shares(question, note_index, M=None):
    M = D if M is None else M
    q, d = count_vector(question), M[note_index]
    part = q * d / (np.linalg.norm(q) * np.linalg.norm(d))
    return {VOCAB[i]: round(float(part[i]), 3) for i in np.nonzero(part)[0]}'''),
("measure",
 "For each question, find where its right note lands in the full ranking. Report how often it is first, and the mean of 1 / rank (the mean reciprocal rank: 1.0 is perfect, 0.5 means second on average).",
'''def measure(M=None):
    firsts, rr = 0, 0.0
    for question, right in QUESTIONS:
        ranked = [i for i, _ in search(question, k=len(NOTES), M=M)]
        rank = ...                   # 1 if the right note is first, 2 if second, ...
        firsts += rank == 1
        rr += 1 / rank
    return firsts, round(rr / len(QUESTIONS), 3)

print(measure())''',
'''try:
    m = measure()
    if tuple(m) == (4, 0.806):
        print("Right: 4 of 6 first, mean reciprocal rank 0.806. Print search() for the two misses and look at which words they shared.")
    else:
        print(f"Not yet: got {m}, expected (4, 0.806). rank = ranked.index(right) + 1.")
except (TypeError, ValueError, ZeroDivisionError):
    print("Not yet: run the cell above first, and replace the ... with ranked.index(right) + 1.")''',
'''def measure(M=None):
    firsts, rr = 0, 0.0
    for question, right in QUESTIONS:
        ranked = [i for i, _ in search(question, k=len(NOTES), M=M)]
        rank = ranked.index(right) + 1
        firsts += rank == 1
        rr += 1 / rank
    return firsts, round(rr / len(QUESTIONS), 3)'''),
("improve",
 "Two fixes. First a tiny stemmer that cuts a few endings, so “store” and “storage” both become “stor”; redefine `words` to use it and rebuild the table. Then weight each word by idf = log(10 / number of notes that use it), the surprise of Lesson 6: a word in every note tells you nothing.",
'''_plain_words = globals().get("_plain_words", words)    # the words of step 1, kept if you run this cell twice
def stem(w):
    for ending in ("ing", "age", "ed", "es", "s", "e"):
        if w.endswith(ending) and len(w) - len(ending) >= 3:
            return w[: -len(ending)]
    return w

def words(text):
    return [stem(w) for w in _plain_words(text)]

VOCAB = sorted({w for note in NOTES for w in words(note)})
POS = {w: i for i, w in enumerate(VOCAB)}
D = np.array([count_vector(note) for note in NOTES])
print("stemmed:", len(VOCAB), "words |", measure())
notes_using = (D > 0).sum(axis=0)
idf = ...                            # log of (number of notes / notes_using), one number per word
print("with idf:", measure(D * idf))''',
'''try:
    a = measure(); b = measure(D * idf)
    if tuple(a) == (5, 0.917) and tuple(b) == (5, 0.917):
        print("Right: stemming lifts it to 5 of 6. idf changes the scores but not the winners on ten notes; with thousands of documents it matters, which is why BM25 (Stage 9) keeps it.")
    else:
        print(f"Not yet: got {a} and {b}, expected (5, 0.917) both times. idf = np.log(len(NOTES) / notes_using).")
except (TypeError, ValueError, ZeroDivisionError):
    print("Not yet: run the cell above first, and replace the ... with np.log(len(NOTES) / notes_using).")''',
'''idf = np.log(len(NOTES) / notes_using)'''),
]

NB_TOP = ("An optional project for the end of Stage 1, with no marks. Six steps, each with a cell to fill in, a check that explains what went wrong, "
          "and a folded answer. NumPy only, and the ten notes are below, so it runs in your browser, in Colab or offline.")

NOTEBOOK = [("md", "## The notes and the questions\n\nTen short maintenance notes, made up for this project, and six questions with the note that answers each."),
            ("code", NOTES)] + project_steps(STEPS) + [
    ("md", "## Done?\n\nRun this cell for a summary. Then try your own notes and questions: the miss that remains, *flying* against *flight*, is the reason Stage 9 learns embeddings instead of counting words."),
    ("code", '''try:
    print("search:", search("my drone shakes in the air"))
    print("why note 7:", shares("my drone shakes in the air", 7))
    print("counts + stemming:", measure(), "| with idf:", measure(D * idf))
    print("the miss:", search("what to do after flying in rain", 2))
except NameError as e:
    print("Not finished yet:", e)'''),
]

LESSON = dict(
    num=1, slug="stage-1-search", stage=1, stage_name="Math foundations", concept="vectors",
    title="A tiny search by hand", short="A tiny search by hand",
    lede="Rank ten short notes against a question by the cosine of their word counts, in NumPy, and see which words decide the order. The first piece of agentRAG, built from Lesson 1.",
    minutes=90, needs="after Stage 1 · optional, no marks",
    sections=S, route=ROUTE, js=[],
    notebook="project-stage-1-search.ipynb", browser=True,
    nb_note="Runs in your browser with nothing installed; the first start downloads Python, so give it a minute. NumPy only.",
    pip="jupyterlab numpy",
    nb_intro="Six steps, from words to a measured search. Each has a check that says what went wrong, and a folded answer.",
    keyterms=[("cosine-similarity", "cosine similarity"), ("dot-product", "dot product"), ("vector", "vector")],
    prev=("Lesson 6 · Information theory", "The last lesson of Stage 1.", "../../lessons/06-information/"),
    next=("Lesson 7 · Linear regression", "Stage 2 starts here.", "../../lessons/07-linear-regression/"),
    next_text="On to Stage 2, where a model learns its numbers from data instead of you choosing them.",
    read='<a href="../../lessons/01-vectors/">Lesson 1</a>, <a href="../../lessons/02-matrices/">Lesson 2</a> and <a href="../../lessons/06-information/">Lesson 6</a>. For the idea of term weighting, Jurafsky and Martin, <i>Speech and Language Processing</i> (3rd edition draft), the chapter on vector semantics (tf-idf).',
)
