"""Shared code for Stage 10 notebooks: Stage 9's search kit plus the drone workshop (s10_world_ref.py, the same file the lesson numbers came from)."""
import os
from lessons import s9common as K9
HERE = os.path.dirname(__file__)
WORLD_SRC = open(os.path.join(HERE, "s10_world_ref.py"), encoding="utf-8").read()
WORLD = WORLD_SRC.split('"""', 2)[2].lstrip("\n")          # the code without its module docstring
SEARCH_SETUP = '''C = build_chunks(D, chunk_fixed, size=200); bm = BM25([c["text"] for c in C]); use_search(C, bm)
T = make_tasks(Q); TASK = {t["id"]: t for t in T}
print(len(T), "tasks:", dict(Counter(t["kind"] for t in T)))'''
KIT = K9.LOAD + "\n" + K9.TOKENS + "\n" + K9.CHUNKERS + "\n" + K9.BM25 + "\n" + WORLD + "\n" + SEARCH_SETUP
REAL_MODEL = '''# Optional, on Colab or your own computer: the same loop with a real open-weight model.
# Qwen2.5-0.5B-Instruct (Apache 2.0, about 0.5 billion parameters) is downloaded once, about 1 GB. Set RUN_REAL = True to try it.
RUN_REAL = False
if RUN_REAL:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(name); lm = AutoModelForCausalLM.from_pretrained(name)
    TOOL_TEXT = "\\n".join(f"- {n}: {s['desc']} Arguments: " + ", ".join(f"{a} ({d})" for a, d in s["args"].items()) for n, s in SCHEMAS.items())
    class RealModel:
        """Same interface as StandIn: start(task), then call with the last result or error; returns the model's reply text."""
        def start(self, task):
            self.msgs = [{"role": "system", "content": "You run a drone workshop. Use one tool per reply, as JSON: "
                          '{"tool": name, "args": {...}}. When you know the answer, reply {"answer": ...}. Tools:\\n' + TOOL_TEXT},
                         {"role": "user", "content": task["text"]}]
        def __call__(self, last_result=None, last_error=None, clear=True):
            if last_result is not None: self.msgs.append({"role": "user", "content": "Result: " + json.dumps(last_result, default=str)[:1500]})
            if last_error is not None: self.msgs.append({"role": "user", "content": "Error: " + last_error})
            ids = tok.apply_chat_template(self.msgs, add_generation_prompt=True, return_tensors="pt")
            out = lm.generate(ids, max_new_tokens=80, do_sample=False)
            text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
            self.msgs.append({"role": "assistant", "content": text}); return text
    real = RealModel(); rs = [run(t, real) for t in T if t["kind"] != "search"]
    print(f"real model: {sum(r['ok'] for r in rs)} of {len(rs)} right, {sum(r['steps'] for r in rs) / len(rs):.1f} steps a task")
else:
    print("Skipped. Set RUN_REAL = True on Colab to run the loop with Qwen2.5-0.5B-Instruct.")'''
