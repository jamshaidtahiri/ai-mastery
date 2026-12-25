"""Stage 6 project · An offline chat program with a fixed answer form. Reference run on the course machine (NumPy),
Dec 24 2026, with Lesson 32's 4-layer character model (int8 weights, data/charlm-shakespeare-int8.npz): ten user lines,
seed k for line k. Free sampling: 0 of 10 replies pass the form checker. Held to the form with character masks: 10 of 10, about 0.4 s
per reply; on average the mask removed 11.3% of the model's probability at each character. llama.cpp grammar (GBNF) for the
same form parsed by llama-cpp-python 0.3.38 (LlamaGrammar.from_string); not run with a real model here. GBNF flags checked
in llama.cpp's grammars/README.md: --grammar, --grammar-file, --json / -j; llama-server: grammar and json_schema fields."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import project_steps

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = open(os.path.join(HERE, "proj06_model.py")).read().strip()
L32, L33, L35 = "../../lessons/32-llm/", "../../lessons/33-llm-engineering/", "../../lessons/35-local-inference/"

S = []
S.append(dict(id="brief", toc="The brief", h2="What you will build", body=f'''
  <p>A chat program that runs on your own machine and always answers in a fixed form that your code can check. You type a line; it answers as a character from a play, in three fields: who speaks, one line of speech, and a mood picked from a list. Every reply parses into a Python dictionary, every time.</p>
  <p>The model is the course’s own: <a href="{L32}">Lesson 32</a>’s small character-level transformer, 800 kB of int8 weights that run in NumPy anywhere, even in your browser. It writes Shakespeare-like nonsense, which is the point: a weak model makes it obvious that the form comes from your code, not from the model being clever. The method is <a href="{L33}">Lesson 33</a>’s character mask, extended to a whole form. The last step writes the same form as a llama.cpp grammar, so you can hold a real open model to it.</p>
  <ul>
   <li><b>Time:</b> an hour or two. Optional, with no marks.</li>
   <li><b>Uses:</b> the transformer and sampling (Lesson 32), structured output and checkers (Lesson 33), llama.cpp (<a href="{L35}">Lesson 35</a>).</li>
   <li><b>Runs:</b> in your browser, in Colab or offline. NumPy only; the model file comes with the course. The optional last part needs llama-cpp-python and a model file of your own.</li>
  </ul>
'''))
S.append(dict(id="steps", toc="The steps", h2="The steps", body='''
  <ol>
   <li><b>The checker first:</b> a function that turns a reply into a dictionary, or rejects it.</li>
   <li><b>The speech line:</b> which characters may come next, so the line ends with . ! or ? between 10 and 80 characters.</li>
   <li><b>A choice from a list:</b> the next characters allowed when the answer must be one of “calm”, “angry” or “merry”.</li>
   <li><b>Hold the model to the form:</b> set the score of every character the form forbids to minus infinity, then sample.</li>
   <li><b>Measure it:</b> ten user lines, free and held; how many replies pass, and how much of the model’s probability the mask threw away.</li>
   <li><b>The same form for a real model:</b> a GBNF grammar for llama.cpp, checked by its parser.</li>
  </ol>
'''))
S.append(dict(id="done", toc="Done when", h2="You are done when", body='''
  <ul>
   <li>Every held reply passes your checker and becomes a dictionary.</li>
   <li>You can say how often free sampling passes, and why.</li>
   <li>You have a grammar file that llama.cpp accepts for the same form.</li>
  </ul>
  <h3>What the reference solution got</h3>
  <p>Free sampling passed the checker for none of the ten replies: the model wrote speeches in the mood field and forgot to end lines. Held to the form, all ten passed, in about 0.4 seconds each on the course machine, for example, to “Who goes there?”: “MAMILLIUS: / ’Tis time consettled by my villain; master hath all perforces. / MOOD: angry”. On average the mask took away 11.3% of the model’s probability at each character, the characters it wanted but the form forbade.</p>
  <p>Look at the moods, though. The model picks one because the form makes it, not because it understood anything, and a tiny model picks badly. A fixed form makes a reply checkable, never correct; checking that the content is right is the subject of Stages 9 and 13.</p>
'''))
S.append(dict(id="real", toc="A real model", h2="The same form with a real open model", body='''
  <p>llama.cpp does the same masking with grammars written in GBNF, its own grammar format. Its documentation describes passing them to <code>llama-cli</code> with <code>--grammar</code> or <code>--grammar-file</code>, to <code>llama-server</code> in the <code>grammar</code> field of a request, and a JSON schema with <code>--json</code> (or <code>-j</code>), or in the server’s <code>json_schema</code> field; a schema only constrains the output and is not put into the prompt, so describe the form in the prompt too. Step 6 writes the grammar and checks that llama-cpp-python’s parser accepts it.</p>
  <p>The notebook’s last cell shows how to use it with any instruction-tuned GGUF model you have, through llama-cpp-python’s <code>grammar=</code> argument. That cell was not run for this page: it needs a real model file, and the course machine has none. The course’s own character model cannot be used there, because its file has no tokenizer that llama.cpp’s grammar engine understands.</p>
'''))
S.append(dict(id="further", toc="Take it further", h2="Take it further", body='''
  <ul>
   <li>Add a field “REPLY TO: ” that must copy a word from the user’s line. How would the mask know the allowed words?</li>
   <li>Measure the time cost of the mask: free and held replies per second.</li>
   <li>Run step 6’s grammar with a real open model and count how often its mood matches the line it wrote.</li>
  </ul>
'''))

ROUTE = [("The brief", "What you build and what it reuses", ["brief"]),
         ("Build it", "Six steps, in the notebook", ["steps", "code"]),
         ("Check it", "Done when, the result, and a real model", ["done", "real", "further"])]

SETUPCELL = '''import json, re, time
import numpy as np

''' + MODEL + '''

UP = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
def name_allowed(name):
    """Lesson 33's rule: a NAME IN CAPITALS, then a colon, then a new line."""
    if name == "": return set(UP)
    if name.endswith(":"): return {"\\n"}
    ok = set(UP) | {" "}
    if len(name) >= 2 and not name.endswith(" "): ok.add(":")
    if len(name) >= 24: ok = {":"} if not name.endswith(" ") else set(UP)
    return ok

USERS = ["Where is my horse?", "The battery is low, my lord.", "Shall we fly tonight?", "Who goes there?", "I bring news from the north.",
         "Is the bridge safe to cross?", "My lord, the rain has stopped.", "What news from the camp?", "Bring me paper and ink.", "Why do you weep?"]
print("model:", cfg, "|", len(CH), "characters")'''

STEPS = [
("the checker first",
 "Write the checker before the generator. The regular expression below matches the whole form; complete `parse_reply` so a good reply becomes a dictionary and anything else gives None.",
'''FORM = re.compile(r"^([A-Z][A-Z ]*[A-Z]):\\n([A-Za-z ,;'\\-]{9,79}[.!?])\\nMOOD: (calm|angry|merry)\\n$")

def parse_reply(text):
    m = FORM.match(text)
    if m is None:
        return None
    return ...                       # {"speaker": ..., "line": ..., "mood": ...} from m.group(1), (2) and (3)

print(parse_reply("YORK:\\nO heavens, we are undone!\\nMOOD: sad\\n"), parse_reply("YORK:\\nO heavens, we are undone!\\nMOOD: angry\\n"))''',
'''try:
    a = parse_reply("YORK:\\nO heavens, we are undone!\\nMOOD: angry\\n"); b = parse_reply("YORK:\\nO heavens, we are undone!\\nMOOD: sad\\n"); c = parse_reply("York:\\nHi.\\nMOOD: calm\\n")
    if a == {"speaker": "YORK", "line": "O heavens, we are undone!", "mood": "angry"} and b is None and c is None:
        print("Right: a good reply becomes a dictionary; 'sad' is not on the list, and 'York' in lower case with a three-letter line fails too.")
    else:
        print(f"Not yet: got {a}. Return {{'speaker': m.group(1), 'line': m.group(2), 'mood': m.group(3)}}.")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and return {'speaker': m.group(1), 'line': m.group(2), 'mood': m.group(3)}.")''',
'''FORM = re.compile(r"^([A-Z][A-Z ]*[A-Z]):\\n([A-Za-z ,;'\\-]{9,79}[.!?])\\nMOOD: (calm|angry|merry)\\n$")

def parse_reply(text):
    m = FORM.match(text)
    if m is None:
        return None
    return {"speaker": m.group(1), "line": m.group(2), "mood": m.group(3)}'''),
("the speech line",
 "Complete the rule for the speech line: letters, spaces and , ; ' - are always fine except a space at the start or after a space; from 10 characters on, . ! or ? may end it; at 79 characters it must end; after the end, only a new line.",
'''LINE_CH = (set("abcdefghijklmnopqrstuvwxyz" + UP + " ,;'-")) & set(CH)
END = set(".!?")

def line_allowed(line):
    if line and line[-1] in END:
        return {"\\n"}
    ok = set(LINE_CH)
    if len(line) >= 10:
        ok |= END
    if len(line) >= 79:
        ok = ...                     # only the ending marks
    if line == "" or line.endswith(" "):
        ok -= {" "}
    return ok

print(sorted(line_allowed("Hark")) == sorted(LINE_CH - {" "} | {" "}), line_allowed("x" * 79))''',
'''try:
    a = line_allowed("x" * 79); b = line_allowed("Hark, who"); c = line_allowed("Hark, who comes?")
    if a == END and "." not in b and c == {"\\n"} and " " not in line_allowed("Hark "):
        print("Right: no ending before 10 characters, nothing but an ending at 79, and only a new line after it. The rule never leaves the model with no way forward.")
    else:
        print(f"Not yet: at 79 characters got {a}. ok = set(END).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with set(END).")''',
'''def line_allowed(line):
    if line and line[-1] in END:
        return {"\\n"}
    ok = set(LINE_CH)
    if len(line) >= 10:
        ok |= END
    if len(line) >= 79:
        ok = set(END)
    if line == "" or line.endswith(" "):
        ok -= {" "}
    return ok'''),
("a choice from a list",
 "For a field that must be one of a few words, the next character must continue one of them; when the prefix is already a whole word, the field may end. Complete `choice_allowed`.",
'''MOODS = ["calm", "angry", "merry"]

def choice_allowed(prefix, options):
    nxt = ...                        # the character after prefix, for every option that starts with prefix and is longer
    if prefix in options:
        nxt = set(nxt) | {"\\n"}
    return set(nxt)

print(choice_allowed("", MOODS), choice_allowed("ca", MOODS), choice_allowed("calm", MOODS))''',
'''try:
    a = choice_allowed("", MOODS); b = choice_allowed("ca", MOODS); c = choice_allowed("calm", MOODS); d = choice_allowed("me", ["me", "merry"])
    if a == {"c", "a", "m"} and b == {"l"} and c == {"\\n"} and d == {"r", "\\n"}:
        print("Right: the model chooses the first letter, and the rest of the word follows. This is how llama.cpp's grammars handle a list of options too.")
    else:
        print(f"Not yet: got {a}, {b}, {c}. nxt = {{o[len(prefix)] for o in options if o.startswith(prefix) and len(o) > len(prefix)}}.")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first. nxt = {o[len(prefix)] for o in options if o.startswith(prefix) and len(o) > len(prefix)}.")''',
'''def choice_allowed(prefix, options):
    nxt = {o[len(prefix)] for o in options if o.startswith(prefix) and len(o) > len(prefix)}
    if prefix in options:
        nxt = set(nxt) | {"\\n"}
    return set(nxt)'''),
("hold the model to the form",
 "The reply loop: for each field, ask the model for scores, forbid what the form forbids, sample, repeat until a new line. The literal \"MOOD: \" is written by your code, not by the model. Complete the mask, and record how much probability it removed.",
'''def reply(user, held=True, seed=0):
    rng = np.random.default_rng(seed)
    ids = [STOI[c] for c in "USER:\\n" + user + "\\n\\n" if c in STOI]
    out, removed = "", []
    for field in ("name", "line", "mood"):
        if field == "mood":
            for c in "MOOD: ":
                ids.append(STOI[c]); out += c
        cur = ""
        for _ in range(100):
            ok = name_allowed(cur) if field == "name" else line_allowed(cur) if field == "line" else choice_allowed(cur, MOODS)
            scores = last_logits(ids[-cfg["ctx"]:]).astype(float)
            p0 = np.exp(scores - scores.max()); p0 /= p0.sum()
            banned = [i for i, c in enumerate(CH) if c not in ok]
            removed.append(float(p0[banned].sum()))
            if held:
                ...                  # give every banned character a score of minus infinity
            p = np.exp(scores - scores.max()); p /= p.sum()
            i = int(rng.choice(len(p), p=p)); ids.append(i); out += CH[i]
            if CH[i] == "\\n":
                break
            cur += CH[i]
    return out, float(np.mean(removed))

print(reply("Who goes there?")[0])''',
'''try:
    r, rm = reply("Who goes there?")
    if parse_reply(r) is not None and 0 < rm < 0.5:
        print(f"Right: {parse_reply(r)}. The mask removed {rm:.1%} of the model's probability per character on average.")
    else:
        print(f"Not yet: the reply {r!r} does not pass the checker. In the if: scores[banned] = -np.inf.")
except (TypeError, ValueError, IndexError):
    print("Not yet: run the cell above first. In the if: scores[banned] = -np.inf.")''',
'''def reply(user, held=True, seed=0):
    rng = np.random.default_rng(seed)
    ids = [STOI[c] for c in "USER:\\n" + user + "\\n\\n" if c in STOI]
    out, removed = "", []
    for field in ("name", "line", "mood"):
        if field == "mood":
            for c in "MOOD: ":
                ids.append(STOI[c]); out += c
        cur = ""
        for _ in range(100):
            ok = name_allowed(cur) if field == "name" else line_allowed(cur) if field == "line" else choice_allowed(cur, MOODS)
            scores = last_logits(ids[-cfg["ctx"]:]).astype(float)
            p0 = np.exp(scores - scores.max()); p0 /= p0.sum()
            banned = [i for i, c in enumerate(CH) if c not in ok]
            removed.append(float(p0[banned].sum()))
            if held:
                scores[banned] = -np.inf
            p = np.exp(scores - scores.max()); p /= p.sum()
            i = int(rng.choice(len(p), p=p)); ids.append(i); out += CH[i]
            if CH[i] == "\\n":
                break
            cur += CH[i]
    return out, float(np.mean(removed))'''),
("measure it",
 "Ten user lines, each answered free and held, with the same seed. Count the replies that pass the checker in each case. In the browser this takes a minute or two.",
'''t0 = time.perf_counter()

free = [reply(u, held=False, seed=k)[0] for k, u in enumerate(USERS)]
held = [reply(u, held=True, seed=k) for k, u in enumerate(USERS)]
passed_free = ...                    # how many replies in free pass parse_reply
passed_held = sum(parse_reply(r) is not None for r, _ in held)
print(f"free: {passed_free} of 10 pass | held: {passed_held} of 10 | mask removed {np.mean([m for _, m in held]):.1%} per character | {time.perf_counter() - t0:.1f} s")
print("a free reply:", repr(free[0]))''',
'''try:
    if passed_free == sum(parse_reply(r) is not None for r in free) and passed_held == 10 and passed_free <= 2:
        print(f"Right: {passed_free} free against 10 held. The free replies are not wrong because the model is broken; nothing told it about the form.")
    else:
        print(f"Not yet: got {passed_free}. passed_free = sum(parse_reply(r) is not None for r in free).")
except (TypeError, ValueError):
    print("Not yet: run the cell above first, and replace the ... with sum(parse_reply(r) is not None for r in free).")''',
'''passed_free = sum(parse_reply(r) is not None for r in free)'''),
("the same form for a real model",
 "llama.cpp holds a model to a grammar written in GBNF: rules of the form `name ::= ...`, with `root` as the whole reply. Complete the `mood` rule, then check that the grammar parses (with llama-cpp-python if it is installed, otherwise with a simple test of the text).",
'''GRAMMAR = r\"\"\"root ::= name ":\\n" line "\\nMOOD: " mood "\\n"
name ::= [A-Z] [A-Z ]* [A-Z]
line ::= [A-Za-z ,;'-]+ [.!?]
mood ::= MOOD_RULE
\"\"\"
mood_rule = ...                      # the three words in double quotes, joined by " | "

grammar_text = GRAMMAR.replace("MOOD_RULE", mood_rule)
open("reply-form.gbnf", "w").write(grammar_text)
print(grammar_text)''',
'''try:
    ok_text = 'mood ::= "calm" | "angry" | "merry"' in grammar_text
    try:
        from llama_cpp import LlamaGrammar
        LlamaGrammar.from_string(grammar_text, verbose=False); how = "llama-cpp-python's parser accepted it"
    except ImportError:
        how = "llama-cpp-python is not installed here, so only the text was tested"
    if ok_text:
        print(f"Right: {how}. reply-form.gbnf holds the same form as your masks, ready for llama-cli --grammar-file.")
    else:
        print('Not yet: mood_rule = " | ".join(f\\'"{m}"\\' for m in MOODS), which gives "calm" | "angry" | "merry".')
except (TypeError, ValueError, NameError, AttributeError):
    print('Not yet: run the cell above first. mood_rule = " | ".join(f\\'"{m}"\\' for m in MOODS).')''',
'''mood_rule = " | ".join(f'"{m}"' for m in MOODS)
grammar_text = GRAMMAR.replace("MOOD_RULE", mood_rule)
open("reply-form.gbnf", "w").write(grammar_text)'''),
]

NB_TOP = ("An optional project for the end of Stage 6, with no marks. NumPy only: the model is Lesson 32's small character model, 800 kB of int8 weights, "
          "so it runs in your browser, in Colab or offline. The optional last cell needs llama-cpp-python and an instruction-tuned GGUF model of your own.")

NOTEBOOK = [("md", "## The model\n\nLesson 32's character-level transformer, as Lesson 33 runs it in NumPy, and Lesson 33's rule for a speaker's name."),
            ("code", SETUPCELL)] + project_steps(STEPS) + [
    ("md", "## Optional: hold a real open model to the same form\n\nNot run for the course page, because it needs a real model file. Put the path of an instruction-tuned GGUF model you have in `MODEL_PATH`. The grammar only constrains the output, so the prompt describes the form as well."),
    ("code", '''MODEL_PATH = ""                       # for example "models/your-model.gguf"
if MODEL_PATH:
    from llama_cpp import Llama, LlamaGrammar
    llm = Llama(model_path=MODEL_PATH, n_ctx=1024, verbose=False)
    prompt = ("Answer as a character from a play. Reply in exactly three lines: a NAME IN CAPITALS followed by a colon, "
              "one line of speech ending with . ! or ?, then MOOD: calm, angry or merry.\\nUSER: Who goes there?\\n")
    out = llm(prompt, grammar=LlamaGrammar.from_string(open("reply-form.gbnf").read(), verbose=False), max_tokens=120)
    text = out["choices"][0]["text"]
    print(text, "->", parse_reply(text if text.endswith("\\n") else text + "\\n"))
else:
    print("Set MODEL_PATH to a GGUF file to try this.")'''),
]

LESSON = dict(
    num=6, slug="stage-6-fixed-form-chat", stage=6, stage_name="Transformers, LLMs and LLM engineering", concept="llmeng",
    title="An offline chat program with a fixed answer form", short="An offline chat program with a fixed answer form",
    lede="A small open model that runs on your machine and always answers in a fixed form your code can check: a checker first, character masks for every field, a measured comparison with free sampling, and the same form as a llama.cpp grammar.",
    minutes=90, needs="after Stage 6 · optional, no marks",
    sections=S, route=ROUTE, js=[],
    notebook="project-stage-6-fixed-form-chat.ipynb", browser=True,
    nb_note="Runs in your browser with nothing installed; the first start downloads Python, so give it a minute. The ten replies in step 5 take a minute or two there.",
    pip="jupyterlab numpy",
    nb_intro="Six steps from a checker to a grammar for a real model. Each has a check that says what went wrong, and a folded answer.",
    keyterms=[("constrained-decoding", "constrained decoding"), ("gguf", "GGUF")],
    prev=("Lesson 38 · Diffusion", "The last lesson of Stage 6.", "../../lessons/38-diffusion/"),
    next=("Lesson 39 · Markov decision processes", "Stage 7 starts here.", "../../lessons/39-mdp/"),
    next_text="On to Stage 7, where a model learns from the results of its own actions.",
    read='<a href="../../lessons/32-llm/">Lesson 32</a>, <a href="../../lessons/33-llm-engineering/">Lesson 33</a> and <a href="../../lessons/35-local-inference/">Lesson 35</a>. llama.cpp grammars: <a href="https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md">grammars/README.md</a>.',
)
