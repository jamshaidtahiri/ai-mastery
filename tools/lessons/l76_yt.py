YT = [
(1, "a manifest check you can trust",
 "Write `same_file(path, expected_sha256)`: True only if the file exists and its SHA-256 equals `expected_sha256`, compared with `hmac.compare_digest` rather than `==` so the time taken does not hint at how many characters matched. Use the `sha256` function above.",
'''import hmac
def same_file(path, expected_sha256):
    ...

print(same_file(os.path.join(B, "config.json"), M["config.json"]["sha256"]))''',
'''import hmac
try:
    ok = same_file(os.path.join(B, "config.json"), M["config.json"]["sha256"])
    bad = same_file(os.path.join(B, "config.json"), "0" * 64)
    gone = same_file(os.path.join(B, "no-such-file"), "0" * 64)
    if ok is True and bad is False and gone is False:
        print("Right: the right hash passes, a wrong one fails, and a missing file fails instead of crashing. The far side should never stop with an error halfway through a check and leave you guessing.")
    else:
        print(f"Not yet: got {ok}, {bad}, {gone}, want True, False, False. Return False when not os.path.exists(path); else hmac.compare_digest(sha256(path), expected_sha256).")
except (TypeError, FileNotFoundError):
    print("Not yet: a missing file must give False, not an error.")''',
'''def same_file(path, expected_sha256):
    if not os.path.exists(path):
        return False
    return hmac.compare_digest(sha256(path), expected_sha256)'''),
(5, "is every package pinned and hashed?",
 "pip's hash-checking mode is all or nothing. Write `lock_problems(text)`: for each non-empty line of a requirements file, report `\"not pinned: NAME\"` when there is no `==`, and `\"no hash: NAME\"` when there is no `--hash=sha256:` followed by 64 hex characters. Return the list of problems (empty when the file is good).",
'''import re
def lock_problems(text):
    problems = []
    for line in text.strip().splitlines():
        ...
    return problems

print(lock_problems(LOCK))''',
'''import re
try:
    good = lock_problems(LOCK)
    bad = lock_problems("numpy==2.3.5 --hash=sha256:" + "a" * 64 + "\\nrequests>=2.0 --hash=sha256:" + "b" * 64 + "\\ntqdm==4.70.2\\nidna==3.22 --hash=sha256:abc")
    if good == [] and bad == ["not pinned: requests", "no hash: tqdm", "no hash: idna"]:
        print("Right: the lesson's lock passes; a range instead of a pin, a missing hash and a short hash are all caught before anything is carried across. pip would refuse these too, but on the far side, where a mistake costs a whole crossing.")
    else:
        print(f"Not yet: got {bad}. The name is re.split('[=<>~! ]', line)[0]; pinned means '==' in line; hashed means re.search(r'--hash=sha256:[0-9a-f]{{64}}', line).")
except (TypeError, ValueError):
    print("Not yet: return a list of strings.")''',
'''def lock_problems(text):
    problems = []
    for line in text.strip().splitlines():
        name = re.split(r"[=<>~! ]", line.strip())[0]
        if "==" not in line:
            problems.append(f"not pinned: {name}")
        elif not re.search(r"--hash=sha256:[0-9a-f]{64}", line):
            problems.append(f"no hash: {name}")
    return problems'''),
(7, "a checklist for one crossing",
 "Write `crossing_ok(record)`: a crossing is approved only if the manifest check found no problems (`record[\"problems\"] == []`), the person who `prepared` the bundle is not the person who `installed` it, and both names are in `record[\"signed_by\"]`. Return True or False.",
'''def crossing_ok(record):
    ...

print(crossing_ok({"problems": [], "prepared": "pcb", "installed": "lead tech", "signed_by": ["pcb", "lead tech"]}))''',
'''try:
    base = {"problems": [], "prepared": "pcb", "installed": "lead tech", "signed_by": ["pcb", "lead tech"]}
    cases = [(base, True), (dict(base, problems=["changed: model/charlm-q4_0.gguf"]), False), (dict(base, installed="pcb", signed_by=["pcb"]), False),
             (dict(base, signed_by=["pcb"]), False), (dict(base, signed_by=["lead tech", "pcb", "auditor"]), True)]
    got = [bool(crossing_ok(r)) for r, _ in cases]
    if got == [w for _, w in cases]:
        print("Right: a clean check, two different people, both signed. Each condition stops a different failure: a changed file, one person acting alone, and nobody answering for what was installed.")
    else:
        print(f"Not yet: got {got}, want {[w for _, w in cases]}. All three conditions must hold.")
except (TypeError, KeyError):
    print("Not yet: return True or False.")''',
'''def crossing_ok(record):
    return (record["problems"] == [] and record["prepared"] != record["installed"]
            and record["prepared"] in record["signed_by"] and record["installed"] in record["signed_by"])'''),
]
