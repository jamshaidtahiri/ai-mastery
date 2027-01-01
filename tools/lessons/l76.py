"""Lesson 76 · Air-gapped deployment.
Sources opened on 29 Dec 2026: pip documentation, Secure installs: hash-checking mode with --hash in a requirements file guards against
remote tampering and network issues; all or nothing; every requirement and dependency pinned with == and hashed; --require-hashes forces
it; --only-binary :all: recommended with it. Package licences read from each wheel's own metadata.
Experiment (Intel Xeon 2.10 GHz, Python 3.13, pip, l76_ref.py; results l76_results.json): pip download of numpy 2.3.5, gguf 0.19.0 and
cryptography 46.0.3 gave 12 wheels, 23,066,901 bytes (gguf needs requests, which brings urllib3, certifi, idna and charset-normalizer);
a lock file with one SHA-256 for each; the course's Q4_0 model, 715,616 bytes. Installed in a Linux network namespace with no network
(a test connection failed to resolve any name): hash-locked install from the bundle worked in 2.04 s; an ordinary pip install failed;
one byte changed in one wheel was refused ("THESE PACKAGES DO NOT MATCH THE HASHES"); a removed wheel was refused, naming it. Hashing all 14
files took 26.4 ms. For a 64-bit Arm board with Python 3.12, numpy 2.3.5 had no wheel under the platform tag manylinux2014_aarch64 and one
under manylinux_2_28_aarch64."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l76_results.json")))
PIP = "https://pip.pypa.io/en/stable/topics/secure-installs/"
BW, BM = R["bundle"]["wheels"], R["bundle"]["model"]
def NB(n): return open(os.path.join(HERE, "l76_nb", n + ".py"), encoding="utf-8").read()

S = []
S.append(dict(id="why", toc="What a gap is", h2="What an air gap is, and what crosses it", body=f'''
  <p>An <a href="{G}air-gap">air-gapped</a> machine has no network connection of any kind: no cable, no Wi-Fi, no phone link. Nothing reaches it, and nothing leaves it, except files that a person carries across on a disk or a memory stick, checked on both sides. Military systems, power stations and the root keys of certificate authorities are kept like this, because a machine nobody can reach over a network cannot be attacked over one.</p>
  <p>The gap changes how you install software. On a connected computer, <code>pip install numpy</code> quietly fetches whatever it needs. On the far side of a gap there is nothing to fetch from. Everything the agent will ever need, every package, every package that package needs, the model and its settings, must be gathered on the connected side, packed into a <a href="{G}offline-bundle">bundle</a>, carried across, checked and installed with no network at all.</p>
  {{STEPS}}
'''))

STEPS = stepper_html("gsteps", "Worked example: one crossing of the gap",
    "The fault reader’s bundle goes from a connected build machine to the drone base’s air-gapped server. Press Play, or use Back and Next.",
    "Step-through of a bundle carried across an air gap: gather, lock, list, carry, check, install", viewbox="0 0 460 260")

S.append(dict(id="bundle", toc="The bundle", h2="Build it: the bundle", body=f'''
  <p>A bundle has four parts. We built one for an agent that needs NumPy, the <code>gguf</code> reader and <code>cryptography</code>:</p>
  <ul>
   <li><b>The packages, as wheels.</b> <code>pip download</code> fetches each package and everything it depends on, as ready-built files called wheels. We asked for 3 packages and got <b>{R["got"]}</b>, {BW["bytes"] / 1e6:.1f} MB. The <code>gguf</code> reader needs <code>requests</code>, and <code>requests</code> brings four more: {", ".join(R["http_stack"])}. Five of the twelve wheels are a web client, for a machine that will never see the web. They are harmless with no network, but every one is code you carry in, so look at what you are given.</li>
   <li><b>A lock file.</b> One line for each wheel: its exact version and the SHA-256 hash of its file, such as <code>idna==3.22 --hash=sha256:31a3…</code>. pip’s <a href="{PIP}">hash-checking mode</a> then refuses any file whose hash differs, and refuses to install anything not listed. It is all or nothing: every package and every dependency must be pinned and hashed.</li>
   <li><b>The model and its settings.</b> Our Q4_0 model, {BM["bytes"]:,} bytes, and a small config file.</li>
   <li><b>A <a href="{G}manifest">manifest</a>.</b> The name, size and SHA-256 of every file in the bundle, written last on the connected side. Hashing all {R["hash"]["files"]} files of our test bundle, the 12 wheels, the lock file and the model, took {R["hash"]["hash_ms"]} ms; we left the config out of that test.</li>
  </ul>
  {quizbox("q1")}
'''))

S.append(dict(id="install", toc="Install offline", h2="Measured: an install with no network at all", body=f'''
  <p>To test the bundle honestly we need a machine with no network. Linux can make one inside the machine: a <b>network namespace</b> is a separate copy of the network with nothing in it. In ours, a test connection to the Python package index failed before it started (“{R["network_error"][:60]}…”). Then:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>what we tried, with no network</th><th>result</th></tr></thead><tbody>
   <tr><td><code>pip install --no-index --find-links bundle/wheels --require-hashes -r requirements.lock</code></td><td>installed in {R["install"]["seconds"]} s; NumPy {R["install"]["imports"].split()[0]} and cryptography {R["install"]["imports"].split()[1]} imported</td></tr>
   <tr><td>an ordinary <code>pip install numpy</code></td><td>failed: “Are you connected to the Internet?”</td></tr>
   <tr><td>the bundle with one byte changed in one wheel</td><td>refused: “THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE … someone may have tampered with them.”</td></tr>
   <tr><td>the bundle with one wheel left behind</td><td>refused: “No matching distribution found for pycparser==3.12”</td></tr>
  </tbody></table></div>
  <p>That is what you want from an air-gapped install: it either installs exactly the files you locked, or it stops and says why. It never goes looking elsewhere, because <code>--no-index</code> means there is nowhere else.</p>
'''))

S.append(dict(id="platform", toc="The right machine", h2="Build for the machine on the far side", body=f'''
  <p>A wheel is built for one kind of processor, one operating system and one Python. The drone base’s server is not your laptop. <code>pip download</code> can fetch wheels for another machine if you tell it which, for example a 64-bit Arm board with Python 3.12:</p>
  <pre><code>pip download -d wheels --only-binary=:all: --python-version 3.12 --platform manylinux_2_28_aarch64 numpy==2.3.5</code></pre>
  <p>We tried it two ways. With the older platform name <code>manylinux2014_aarch64</code>, pip found no NumPy 2.3.5 wheel at all; with <code>manylinux_2_28_aarch64</code> it found one. The newest NumPy is built only for newer Linux systems. So check the far side first: its processor, its operating system’s age and its Python version, and test-install the bundle on a machine that matches it before you carry it.</p>
  <p><code>--only-binary=:all:</code> matters too: it refuses packages that would have to be compiled from source during the install, which needs compilers on the far side and runs build scripts there. pip’s own advice is to use it with hash checking.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="lab", toc="Crossing lab", h2="Try it: carry a bundle across", body='''
  <p>Choose what happens to the bundle on the way, then check it on the far side, first with the manifest and then with pip’s hash-locked install.</p>
  <div class="ctl">
   <label><input type="checkbox" id="gb"> a byte changes in the model file</label>
   <label><input type="checkbox" id="ga"> someone adds a wheel</label>
   <label><input type="checkbox" id="gm"> a wheel is left behind</label>
   <label><input type="checkbox" id="gp"> the wheels were built for the wrong machine</label>
   <button id="ggo" class="pri">Check on the far side</button></div>
  <div class="res" id="gres" aria-live="polite"></div>
  <pre id="glog" class="small" style="max-height:16rem;overflow:auto"></pre>
  <ol class="try">
   <li>Change a byte in the model. Which check catches it, the manifest or pip? Why does pip not see it?</li>
   <li>Add a wheel. What does the manifest say, and would pip install it?</li>
   <li>Pick the wrong machine. Which check passes, and when would you find out?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: keeping a board up to date offline", body=f'''
  <ul>
   <li><b>Small enough to carry.</b> Our bundle was {(BW["bytes"] + BM["bytes"]) / 1e6:.1f} MB and checked in {R["hash"]["hash_ms"]} ms. A real model adds hundreds of megabytes to a few gigabytes; hashing is still seconds.</li>
   <li><b>Keep a mirror on the far side.</b> A folder of approved wheels and models on the air-gapped server lets every board install from it, so each crossing brings only what changed.</li>
   <li><b>Updates are crossings.</b> A security fix for one package is a new bundle, a new lock and a new manifest, checked like the first. Plan for it before the first deployment, not after.</li>
   <li><b>Time and certificates.</b> A machine that never connects never sets its clock from the network, and certificates in packages such as <code>certifi</code> expire. Neither matters if nothing uses them; check that nothing does.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: the gap is only as good as the crossing", body='''
  <ul>
   <li><b>Media carry attacks.</b> Famous attacks on air-gapped sites crossed on memory sticks. Use media only for this, check them on a separate machine before they touch the far side, and let files go one way.</li>
   <li><b>Check twice, on both sides.</b> The manifest catches files changed, added or missing on the way; pip’s hashes catch wheels that do not match the lock. Each misses what the other catches: pip never reads the model file.</li>
   <li><b>A hash only says “same as before”.</b> If the connected side was already compromised, the manifest faithfully lists the bad file. Lesson 77 signs the manifest and keeps a bill of materials, so you know who made it and from what.</li>
   <li><b>Two people for a crossing.</b> One prepares the bundle, another checks and installs it, and both sign the record. No one person can slip a file in.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where you meet the same idea", body='''
  <ul>
   <li><b>Certificate authorities.</b> The root keys that the web’s security rests on are kept on machines that are never connected, used in recorded ceremonies with several people present.</li>
   <li><b>Ships and submarines.</b> Software is loaded in port, from checked media, and must run for months with nothing more.</li>
   <li><b>Moving house.</b> You pack, label every box and list what is in it; on arrival you check the list before you unpack. A missing box shows; so does one that is not yours.</li>
  </ul>
'''))

for _s in S: _s["body"] = _s["body"].replace("{STEPS}", STEPS)

ROUTE = [("Pack it", "Sections 1–2 · what an air gap is, the bundle", ["why", "bundle"]),
         ("Install it", "Sections 3–4 · with no network, for the right machine", ["install", "platform"]),
         ("Carry and keep it", "Sections 5–8, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["We asked pip for 3 packages. Why did the bundle hold 12?", ["Each package brings what it needs, and those bring theirs", "pip downloads several old versions of each package, just in case", "Wheels are always split into four files", "The model needed eight"], 0, "Dependencies of dependencies.",
   [None, "It fetches one version each.", "One wheel is one file.", "The model is not a package."]],
  ["What does a lock file with hashes give you?", ["A faster install, because pip can skip the network", "Smaller wheels", "An install that refuses any changed file", "Automatic updates when you connect"], 2, "Exact files, or nothing.",
   ["Speed is not the point.", "Size is unchanged.", None, "It stops updates, on purpose."]],
 ],
 "q2": [
  ["With no network and a hash-locked install, what happened to a wheel with one byte changed?", ["pip installed it and printed a warning", "pip refused the install", "pip fetched a clean copy from the internet", "pip skipped that one package"], 1, "There is nowhere to fetch from, and the hash did not match.",
   ["It does not install a mismatch.", None, "--no-index and no network.", "All or nothing."]],
  ["Why did pip find no NumPy 2.3.5 for the Arm board with the platform name manylinux2014_aarch64?", ["NumPy does not run on Arm processors of any kind at all", "That NumPy is built only for newer Linux systems", "The board has no Python", "The download was blocked"], 1, "Match the far side’s platform.",
   ["It does, under another name.", None, "Python 3.12 was named.", "The other name worked at once."]],
 ],
 "final": [
  ["What may cross an air gap?", ["Files carried on checked media, one way", "Only a cable that is switched off at night", "Wi-Fi, if it is encrypted", "Nothing ever, not even the model"], 0, "No network of any kind.",
   [None, "A cable is a network.", "Encrypted Wi-Fi is still a network.", "Then nothing could be installed."]],
  ["What does --no-index tell pip?", ["To install without checking any of the hashes at all", "To look only in the given folder, never an index", "To skip dependencies", "To use the newest versions"], 1, "There is nowhere else to look.",
   ["Hashes are a separate flag.", None, "It still needs them in the folder.", "Versions come from the lock."]],
  ["A byte changed in the model file on the way. Which check catches it?", ["pip's hash-checking", "The manifest", "Neither", "The network namespace"], 1, "pip never reads the model file.",
   ["pip checks wheels only.", None, "The manifest lists every file.", "That only stops the network."]],
  ["Why test the install inside a network namespace with no network?", ["It is faster than a real install, because there is no network to wait for", "It makes the wheels smaller", "It proves nothing in the install reaches for the internet", "It signs the bundle"], 2, "A hidden download would fail there.",
   ["Speed is not the point.", "Size is unchanged.", None, "Signing is Lesson 77."]],
  ["What does --only-binary=:all: prevent?", ["Packages that must be compiled while installing", "Installing more than one package at the same time from the folder", "Reading the model", "Using a lock file"], 0, "No build scripts or compilers on the far side.",
   [None, "Many install together.", "It is about packages.", "They work together."]],
  ["The connected build machine was already compromised. What does the manifest tell you?", ["It flags the files that the attacker changed", "Only that files match what was written, bad ones too", "Nothing at all, because hashes can never be trusted on any machine", "Which person made each file"], 1, "A hash says “same as before”, not “good”.",
   ["It was written after the change.", None, "They are reliable for sameness.", "That needs a signature and a record (Lesson 77)."]],
  ["Five of the twelve wheels were a web client. What should you do?", ["Delete them from the bundle and hope the install still works", "Ignore them, because nothing on the far side is ever checked", "Look at each, and accept or replace what needs them", "Add more wheels to balance them"], 2, "Every file carried in is code you trust.",
   ["Then gguf will not install.", "Everything carried in is checked.", None, "That makes no sense."]],
  ["Who should check and install a bundle on the far side?", ["The same person who prepared it, to save time", "Anyone at the base, with no record", "Nobody, because the hashes already prove it is safe", "A second person, with both signing the record"], 3, "No one person can slip a file in.",
   ["One person can slip a file in.", "Then nobody answers for it.", "Hashes say same, not safe.", None]],
 ],
}

STEPSJS = r'''
const GS=[['gather','On the connected build machine: pip download fetches 3 packages and 9 they depend on, as 12 wheels.',['wheels'],0],
 ['lock','Write the lock file: one exact version and one SHA-256 for each wheel.',['wheels','lock'],0],
 ['list','Add the model and its config, then write the manifest: name, size and SHA-256 of every file.',['wheels','lock','model','manifest'],0],
 ['carry','Copy the bundle to a memory stick used only for this. The stick crosses the gap; nothing else does.',['wheels','lock','model','manifest'],1],
 ['check','On the far side: check the stick on a separate machine, then check every file against the manifest.',['wheels','lock','model','manifest'],2],
 ['install','Install with --no-index and --require-hashes: exactly the locked files, or a clear stop.',['wheels','lock','model','manifest'],3]];
function drawG(st,i){i=Math.max(0,Math.min(i,GS.length-1));const s=GS[i];let h='';
 h+=`<text x="20" y="24" style="font:600 12px var(--f-mono);fill:var(--mute)">CONNECTED</text><text x="320" y="24" style="font:600 12px var(--f-mono);fill:var(--mute)">AIR-GAPPED</text>`;
 h+=`<line x1="230" y1="10" x2="230" y2="240" style="stroke:var(--hot);stroke-width:2;stroke-dasharray:6 4"/>`;
 const x0=[20,150,330,330][s[3]];s[2].forEach((n,j)=>h+=`<rect x="${x0}" y="${40+j*36}" width="110" height="26" rx="5" style="fill:var(--card);stroke:var(--acc)"/><text x="${x0+55}" y="${58+j*36}" text-anchor="middle" style="font:12px var(--f-body);fill:var(--ink)">${n}</text>`);
 if(s[3]>=2)h+=`<text x="345" y="210" style="font:12px var(--f-body);fill:var(--ok)">${s[3]===2?'checked':'installed'}</text>`;return h}
AM.stepper('gsteps',{steps:GS.map(x=>[x[0],x[1],'']),draw:drawG});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
function go(){const B=$('gb').checked,A=$('ga').checked,M=$('gm').checked,P=$('gp').checked;const log=[];let man=[],pip=[];
 if(B)man.push('changed: model/charlm-q4_0.gguf');if(A)man.push('not in the manifest: wheels/helper-1.0-py3-none-any.whl');if(M)man.push('missing: wheels/pycparser-3.12-py3-none-any.whl');
 if(M)pip.push('ERROR: No matching distribution found for pycparser==3.12');
 if(P&&!M)pip.push('ERROR: … is not a supported wheel on this platform');
 log.push('manifest check: '+(man.length?'\n  '+man.join('\n  '):'all 15 files match (12 wheels, lock, model, config)'));
 log.push('pip install --no-index --require-hashes: '+(pip.length?'\n  '+pip.join('\n  '):'installed exactly the 12 locked wheels'+(A?' (the added wheel is not in the lock, so pip ignores it)':'')));
 if(B&&!M&&!P)log.push('pip never reads the model file, so only the manifest saw the change.');
 if(P)log.push('The manifest only says the files arrived unchanged; whether they suit the machine shows at install. Test on a matching machine before you carry.');
 const ok=!man.length&&!pip.length;$('gres').innerHTML=`<div><span>Manifest</span><b>${man.length?'stop':'pass'}</b></div><div><span>Hash-locked install</span><b>${pip.length?'stop':'pass'}</b></div><div><span>Safe to deploy</span><b>${ok?'yes':'no'}</b></div>`;
 $('glog').textContent=log.join('\n\n')}
['gb','ga','gm','gp'].forEach(i=>$(i).oninput=go);$('ggo').onclick=go;go();
'''

LESSON = dict(
    num=76, slug="76-air-gapped-deploy", stage=12, stage_name="Edge and secure deployment", concept="airgap",
    title="Air-gapped deployment", short="Air-gapped deployment",
    lede="An air-gapped machine is never connected to any network, so everything it needs must be carried in and checked. You will build a bundle of locked, hashed packages and a model, install it in a network that does not exist, and see what stops a changed or missing file.",
    minutes=45, needs="needs Lesson 75",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-76-air-gapped-deploy.ipynb",
    nb_note="Sections 1 to 3 run in the browser version, which needs nothing installed; the first start downloads Python, so give it a minute. Section 4 runs pip itself, so run it in Colab or on your own computer.",
    nb_intro="Now build the checks yourself: a manifest, its verifier against changed, added and missing files, a lock file, and an install with no index.",
    keyterms=[("air-gap", "air gap"), ("offline-bundle", "offline bundle"), ("manifest", "manifest"), ("hash-lock", "hash-locked install")],
    prev=("Lesson 75 · Edge hardware budgets", "What fits, and how fast.", "../75-edge-hardware/"),
    next=("Lesson 77 · Supply-chain integrity", "Who made each file.", "../77-supply-chain/"),
    next_text="A hash proves a file is the same as before, not that it was good. Lesson 77 signs the bundle and lists what each part was made from, so the far side knows who made it.",
    read=f'Labonne and Iusztin, <i>LLM Engineer’s Handbook</i> (Packt, 2024), chapters 10 and 11, on deploying and operating a model service; then pip’s <a href="{PIP}">Secure installs</a> page.',
)

CHEAT = dict(
    lede="What crosses an air gap, the four parts of a bundle, and what each check caught. Prints on one sheet.",
    key_aria="an air-gapped machine gets files only by carried media; a bundle holds wheels, a hash lock, the model and a manifest; install with no index and required hashes",
    key=[(None, "carry, check, install", "Bundle", "wheels + lock + model + manifest"), ("pip", "--no-index --require-hashes", "Test", "with no network")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>An <a href="../../../glossary/#air-gap">air gap</a> means no network at all. Gather an <a href="../../../glossary/#offline-bundle">offline bundle</a> on the connected side, list it in a <a href="../../../glossary/#manifest">manifest</a>, carry it, check it, and install with a <a href="../../../glossary/#hash-lock">hash-locked install</a> and no index.</p>'),
     dict(h="Our bundle", body=f'<table><tr><td>asked / got</td><td class="eq">3 / {R["got"]} wheels</td></tr><tr><td>wheels</td><td class="eq">{BW["bytes"] / 1e6:.1f} MB</td></tr><tr><td>install, no network</td><td class="eq">{R["install"]["seconds"]} s</td></tr><tr><td>hash 14 files</td><td class="eq">{R["hash"]["hash_ms"]} ms</td></tr></table>'),
     dict(h="What stopped", body='<table><tr><td>byte changed in a wheel</td><td class="eq">pip refused</td></tr><tr><td>wheel left behind</td><td class="eq">pip refused</td></tr><tr><td>model file changed</td><td class="eq">manifest only</td></tr><tr><td>ordinary install</td><td class="eq">failed</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Dependencies bring dependencies.</li><li>Build for the far side’s platform.</li><li>Hashes say same, not safe.</li><li>Two people per crossing.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>pip download -d wheels --only-binary=:all: --platform manylinux_2_28_aarch64 --python-version 3.12 -r reqs.txt\npip install --no-index --find-links wheels --require-hashes -r requirements.lock</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Sections 1 to 3 run in the browser lab; section 4 runs pip, "
          "so run it in Colab or on your own computer.")
NOTEBOOK = [
 ("md", "## 1. A manifest: every file, its size and its hash"),
 ("code", NB("c1")),
 ("md", "## 2. Check the bundle on the far side"),
 ("code", NB("c2")),
 ("md", "## 3. A hash-locked requirements file"),
 ("code", NB("c3")),
 ("md", "## 4. Download, then install with no index (Colab or your own computer)"),
 ("code", NB("c4")),
 ("md", "## Try changing this\n\n- Add a check to `verify` that the config file points to a model file that is in the manifest.\n- Download a bundle for a 64-bit Arm board with `--platform manylinux_2_28_aarch64 --python-version 3.12`. Which wheels change, and which stay the same (look for `none-any` in the names)?\n- Write the steps of a crossing as a checklist that two people sign, with the manifest's own hash on it."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l76_yt.py"))

F = "../lessons/76-air-gapped-deploy/"
TERMS = [
 dict(id="air-gap", name="Air gap", also="air-gapped system, offline network", defn="A machine or network with no connection of any kind to other networks; files reach it only on carried media, checked on both sides.",
      phys=f"Our test stood in for one with a Linux network namespace: a test connection failed, an ordinary pip install failed, and the bundle installed in {R['install']['seconds']} s.", first=(F + "#why", "Lesson 76 · 1 What an air gap is"), rel=["offline-bundle", "manifest", "hash-lock"]),
 dict(id="offline-bundle", name="Offline bundle", also="wheelhouse, deployment bundle", defn="Everything an offline machine needs to install and run a system, gathered on the connected side: packages as wheels, a hash lock, the model, its settings and a manifest.",
      phys=f"Asking for 3 packages gave {R['got']} wheels, {BW['bytes'] / 1e6:.1f} MB, five of them a web client that gguf depends on.", first=(F + "#bundle", "Lesson 76 · 2 The bundle"), rel=["air-gap", "manifest"]),
 dict(id="manifest", name="Manifest", also="file list with hashes, checksum list", defn="A list of every file in a bundle with its size and hash, written on the sending side and checked on the receiving side, so changed, added and missing files show.",
      phys=f"For 14 files it took {R['hash']['hash_ms']} ms to hash; it caught a changed model file that pip, which reads only wheels, could not.", first=(F + "#bundle", "Lesson 76 · 2 The bundle"), rel=["offline-bundle", "hash-lock", "provenance"]),
 dict(id="hash-lock", name="Hash-locked install", also="pip hash-checking mode, --require-hashes", defn="An install from a requirements file in which every package is pinned to one version and one file hash, so any other file is refused and nothing unlisted is installed.",
      phys="With one byte changed in one wheel, pip refused: “THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE”.", first=(F + "#install", "Lesson 76 · 3 Install offline"), rel=["manifest", "offline-bundle"]),
]
