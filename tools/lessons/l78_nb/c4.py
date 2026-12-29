# The sandbox ladder, rungs 2 and 3, on a Linux machine (Colab or your own). The browser lab cannot start processes.
import subprocess, os
if "pyodide" in sys.modules or sys.platform == "emscripten":
    print("Skipped: the browser lab cannot start processes. Open the notebook in Colab.")
else:
    import resource
    def limits(cpu_s=2, mem_mb=512):
        def pre():
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
            resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
            resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
        return pre
    spin = "import time\nt=time.time()\nwhile time.time()-t<10: pass\nprint('ran 10 s')"
    hog = "b = bytearray(2 * 1024**3)\nprint('took 2 GB')"
    for name, code in (("10 s of CPU", spin), ("2 GB of memory", hog)):
        t = time.time(); p = subprocess.run([sys.executable, "-I", "-c", code], preexec_fn=limits(), capture_output=True, text=True)
        print(f"{name:<15} ->", p.stdout.strip() or f"stopped (exit {p.returncode}) after {time.time() - t:.1f} s", ("MemoryError" if "MemoryError" in p.stderr else ""))
