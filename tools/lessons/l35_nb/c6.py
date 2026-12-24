# Optional, needs llama-cpp-python (pip install llama-cpp-python; it compiles llama.cpp, which takes some minutes).
try:
    from llama_cpp import Llama
except ImportError:
    Llama = None
    print("Skipped: llama-cpp-python is not installed here (the browser lab cannot run it). Install it in Colab or on your own computer.")
if Llama is not None:
    CH = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"; S = {c: i for i, c in enumerate(CH)}
    llm = Llama(model_path="data/charlm-q4_0.gguf", n_ctx=128, n_threads=4, verbose=False, logits_all=True)
    def write(prompt, n, cache=True):
        seq = [S[c] for c in prompt]; llm.reset(); llm.eval(seq); out = ""
        for _ in range(n):
            i = int(np.argmax(llm.scores[llm.n_tokens - 1])); out += CH[i]; seq.append(i)
            if cache: llm.eval([i])
            else: llm.reset(); llm.eval(seq)      # throw the cache away and read everything again
        return out
    for cache in (True, False):
        t = time.perf_counter(); text = write("ROMEO:\n", 100, cache)
        print(f"cache {'on ' if cache else 'off'}: {1000 * (time.perf_counter() - t):6.1f} ms for 100 characters | {text[:50]!r}")
