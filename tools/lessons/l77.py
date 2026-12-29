"""Lesson 77 · Supply-chain integrity.
Sources opened on 29 Dec 2026: SLSA v1.2 (Approved; Community Specification License 1.0): supply-chain threats A to I (producer, authoring,
source management, external build parameters, build process, artifact publication, distribution channel, package selection, usage) and Build
track levels L0 to L3; CycloneDX v1.7 released 21 Oct 2025 (OWASP), v1.6 ratified as ECMA-424 1st edition; the CycloneDX AI models and model
cards page (machine-learning-model component, pedigree.ancestors, modelCard.modelParameters.datasets, considerations); the safetensors README
(format: 8-byte little-endian header length, JSON header with dtype, shape and data_offsets, then the byte buffer; Apache 2.0); the sigstore
model-transparency README (OpenSSF; signs with Sigstore or with keys, certificates or PKCS #11; in-toto statement in a DSSE envelope, predicate
https://model_signing/signature/v1.0); PyPI model-signing 1.1.1 (Apache-2.0); MITRE ATLAS 2026.10 data (AML.T0010 Supply Chain Compromise with
.003 Model Repository, AML.T0011.000 Unsafe AI Artifacts, AML.T0115 Publish Poisoned AI Artifacts, AML.T0018.000 Poison AI Model, mitigations
AML.M0013 Code Signing, AML.M0014 Verify AI Artifacts, AML.M0025 Maintain AI Dataset Provenance); OWASP LLM Top 10 2026 (LLM04 Supply Chain,
LLM05 Data and Model Poisoning) and OWASP Top 10 for Agentic Applications (ASI04 Agentic Supply Chain Vulnerabilities); Egashira et al. 2024,
arXiv 2405.18137 (a model can be benign in full precision and harmful once quantised).
Experiment (Intel Xeon 2.10 GHz, Python 3.13, l77_ref.py and l77_aibom_ref.py; results l77_results.json): model-signing 1.1.1, key method with an
EC P-256 key, inside a Linux network namespace with no network: sign 0.30 s and verify 0.30 s for the course's Q4_0 model and its config (most
of it the tool starting); no transparency-log entry; verification refused one flipped bit, a changed config, an added file, a removed file and
the wrong public key; an Ed25519 key failed in that version ("no attribute 'curve'"); two packages it imports (certifi, pyOpenSSL) had to be
added by hand. Ed25519 with cryptography over a 171-byte manifest: sign 27.9 us, verify 88.6 us, 64-byte signature, 32-byte public key; hashing
the two files 0.89 ms. A folder holding a pickle payload signed and verified; loading the pickle ran its code. torch 2.16.0 refused it by default
(weights_only: "Unsupported global: GLOBAL print"), and ran it with weights_only=False. F16 and Q4_0 of the same model have different SHA-256.
A CycloneDX 1.7 bill of materials for the bundle (14 components, 5,911 bytes) passed the official 1.7 JSON schema in cyclonedx-python-lib
11.14.0 (Apache-2.0); 5 of 12 wheels had a licence expression, 7 only an older licence field or a classifier."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l77_results.json")))
SLSA = "https://slsa.dev/spec/v1.2/"
CDX = "https://cyclonedx.org/use-cases/ai-models-and-model-cards/"
ST = "https://github.com/huggingface/safetensors"
MT = "https://github.com/sigstore/model-transparency"
E = R["ed25519"]
def NB(n): return open(os.path.join(HERE, "l77_nb", n + ".py"), encoding="utf-8").read()

S = []
S.append(dict(id="why", toc="Who made it?", h2="Who made this file, and from what?", body=f'''
  <p>Lesson 76 carried a bundle across a gap and checked that every file arrived unchanged. That leaves the bigger question: was the file right <em>before</em> it left? The model, the packages and the data all came from somewhere: a download, a colleague, a conversion you ran last week. Each place they passed through is a link in the <a href="{G}supply-chain-attack">supply chain</a>, and an attacker only needs one weak link.</p>
  <p><a href="{SLSA}threats-overview">SLSA</a>, an open framework for supply-chain security, lists where things go wrong, from A to I: a dishonest producer, an unreviewed change, a hacked source host, a build fed the wrong inputs, a hacked build machine, a bad file uploaded, a hacked mirror, a look-alike package name, and unsafe use. AI adds its own items to carry: model files, datasets, and every converted or merged copy of a model. Three tools cover most of it:</p>
  <ul>
   <li><b>A <a href="{G}digital-signature">signature</a></b> proves who published a file and that it has not changed since.</li>
   <li><b>An <a href="{G}ai-bom">AI bill of materials</a></b> lists what the system is made of and what each part came from.</li>
   <li><b>A <a href="{G}weights-only-format">weights-only format</a></b> makes sure that loading a model reads numbers and runs nothing.</li>
  </ul>
'''))

STEPS = stepper_html("ssteps", "Worked example: sign on one side, verify on the other",
    "The publisher signs the fault reader’s model folder; the drone base checks it with no network. Press Play, or use Back and Next.",
    "Step-through of signing a manifest with a private key and verifying it with a public key, then a flipped bit refused", viewbox="0 0 460 250")

S.append(dict(id="sign", toc="Sign it", h2="What a signature is, with small numbers first", body=f'''
  <p>A hash (Lesson 76) is a fingerprint: change one bit of a file and the fingerprint changes. But anyone can compute a fingerprint, so an attacker who changes the file can also write a new manifest. A signature fixes that. It uses two keys that belong together: a <b>private key</b>, kept secret by the publisher, makes the signature; a <b>public key</b>, given to everyone, checks it. Only the private key can make a signature that the public key accepts.</p>
  <div class="note"><b>Worked example with clock arithmetic.</b> “mod 33” means “keep the remainder after dividing by 33”, like a clock with 33 hours. Take a public key <b>(n = 33, e = 3)</b> and a private key <b>d = 7</b>. Suppose a file’s fingerprint, made small, is <b>h = 4</b>.<br>
   Sign: s = h<sup>d</sup> mod 33 = 4<sup>7</sup> mod 33 = 16,384 mod 33. Since 33 × 496 = 16,368, the remainder is <b>s = 16</b>.<br>
   Verify: s<sup>e</sup> mod 33 = 16<sup>3</sup> mod 33 = 4,096 mod 33. Since 33 × 124 = 4,092, the remainder is <b>4 = h</b>. It matches, so the signature is good.<br>
   A forger who changes the file gets a new fingerprint, say h = 5, and needs the s with s<sup>3</sup> mod 33 = 5. Finding it means knowing d, and finding d means splitting 33 into 3 × 11. With 33 that is easy; with a number 600 digits long nobody can.</div>
  <p>That is the RSA method in miniature. The method we use, <b>Ed25519</b>, rests on different maths (points on a curve) but works the same way for you: sign with the private key, verify with the public key, and changing anything makes verification fail. In general, for a message m: <code>signature = sign(private key, m)</code> and <code>verify(public key, m, signature)</code> → yes or no. You never sign a large file directly: you sign its manifest, and the manifest’s hashes vouch for each file.</p>
  {{STEPS}}
  {quizbox("q1")}
'''))

TROWS = "".join(f'<tr><td>{k}</td><td>refused: “{v["says"].split("error: ")[-1][:70]}…”</td></tr>' for k, v in R["tamper"].items())
S.append(dict(id="measured", toc="Measured", h2="Measured: signing a model folder offline", body=f'''
  <p>We signed the course’s Q4_0 model and its config with <a href="{MT}">model-signing</a> {R["ms_version"]}, the OpenSSF project’s tool (Apache 2.0), using its plain-key method, inside a Linux network namespace with no network. Signing took {R["sign"]["seconds"]} s and verifying {R["verify"]["seconds"]} s, most of it the tool starting up. The signature file holds an in-toto statement listing both files with their SHA-256, wrapped in a signed envelope. It has {R["statement"]["tlog_entries"]} transparency-log entries: offline there is no public log to record the signature in, so keeping the keys safe is entirely your job.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>what we did to the folder or the key</th><th>verification</th></tr></thead><tbody>
   <tr><td>nothing</td><td>“Verification succeeded”</td></tr>
   {TROWS}
   <tr><td>checked with someone else’s public key</td><td>refused: “Key mismatch: The public key hash … does not match …”</td></tr>
  </tbody></table></div>
  <p>Two honest notes from the install. In version {R["ms_version"]} an Ed25519 key failed with this tool (“no attribute 'curve'”), so we used an EC P-256 key, which worked. And two packages the tool imports, certifi and pyOpenSSL, were missing after the install and had to be added by hand. Test a signing tool on your own setup before you depend on it.</p>
  <p>The same job in twenty lines of our own, with Ed25519 from the <code>cryptography</code> library: hashing the two files took {E["hash_ms"]} ms, signing the {E["manifest_bytes"]}-byte manifest {E["sign_us"]} µs and verifying it {E["verify_us"]} µs. The signature is {E["sig_bytes"]} bytes and the public key {E["pub_bytes"]} bytes. Checking a signature costs nothing worth worrying about, even on a small board.</p>
'''))

S.append(dict(id="notsafe", toc="Signed is not safe", h2="A signature proves who and unchanged, never safe", body=f'''
  <p>A signature tells you two things: the file is exactly what the key’s owner published, and the key’s owner published it. It says nothing about whether the file is good. A careless or dishonest publisher signs a bad file just as easily.</p>
  <p>Old PyTorch files show why this matters. They use Python’s <code>pickle</code> format, which stores not only numbers but instructions for rebuilding objects, and those instructions can call any Python function while the file loads. We made a harmless one whose only instruction is to print a line, put it in a folder and signed the folder. The signature verified (“{R["signed_unsafe"]["says"]}”). Loading it printed: “{R["torch_load_weights_only_false"]}” An attacker’s file would run something worse.</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>how we loaded the same file</th><th>result</th></tr></thead><tbody>
   <tr><td><code>pickle.loads</code></td><td>ran the instruction</td></tr>
   <tr><td><code>torch.load(path)</code> in PyTorch {R["torch"].split("+")[0]} (weights only by default)</td><td>refused: “{R["torch_load_default"].split("error: ")[-1][:62]}…”</td></tr>
   <tr><td><code>torch.load(path, weights_only=False)</code></td><td>ran the instruction</td></tr>
  </tbody></table></div>
  <p>The fix is a format that cannot hold instructions. <a href="{ST}">safetensors</a> is 8 bytes giving the header’s length, a JSON header naming each tensor’s type, shape and position, and then raw numbers; GGUF, which llama.cpp uses, is also data only. Reading them parses a header and copies numbers. Convert pickle checkpoints once, on an isolated machine, and carry only the converted files.</p>
  <p>Quantisation adds a twist: Egashira and colleagues showed a model can be built to behave well in full precision and badly once it is quantised (<a href="https://arxiv.org/abs/2405.18137">arXiv 2405.18137</a>). A signature on the full-precision model says nothing about the 4-bit copy. The only way to know a model behaves is to test it, the copy you will actually run, which is Lesson 81.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="newitems", toc="New items", h2="Converted and merged weights are new items", body=f'''
  <p>When you quantise a model, merge a LoRA adapter into it or convert it from one format to another, the result is a new file, not a copy. The course’s F16 model hashes to <code>{R["convert"]["f16"]}…</code> and its Q4_0 version to <code>{R["convert"]["q4"]}…</code>; they share no bytes of their fingerprint, and the F16 signature cannot vouch for the Q4_0 file. Every conversion is a build, and each build needs its own record: what went in (the parent’s hash, the tool and its version, the settings), what came out (the child’s hash), and who ran it.</p>
  <p>SLSA grades how far you can trust such a record. At <b>Build L1</b> the record, called provenance, exists. At <b>L2</b> a hosted build service makes and signs it, so the person running the build cannot quietly edit it. At <b>L3</b> the build service is hardened so that one build cannot tamper with another or with the signing key. A conversion run by hand on your own computer reaches L1 at best: write the record, but know that it rests on trusting you. For a defence system, run conversions on a dedicated build machine that only does that, with the record signed by a key that only that machine holds.</p>
'''))

AB = R["aibom"]
S.append(dict(id="bom", toc="Bill of materials", h2="Build it: an AI bill of materials", body=f'''
  <p>A bill of materials is the ingredients list of a system. <a href="{CDX}">CycloneDX</a>, an OWASP standard (version 1.7, released 21 October 2025; 1.6 is the ECMA-424 standard), has a component type for a machine-learning model. Its entry can hold the model’s hashes, a <code>pedigree</code> naming the parent model it was made from, and a <code>modelCard</code> naming its task and the datasets it was trained on. Packages are listed as libraries with their versions, hashes and licences.</p>
  <p>We wrote one for the Lesson 76 bundle: the Q4_0 model with its F16 parent, the Tiny Shakespeare data it was trained on, and the twelve wheels. It has {AB["components"]} components in {AB["bytes"]:,} bytes, and it passed the official CycloneDX 1.7 JSON schema. Reading the licences from each wheel’s own metadata was less tidy than you might hope: 5 of the 12 wheels state a modern licence expression; the other 7 give only an older free-text field or a classifier line, so a person has to read them.</p>
  <p>Keep the bill of materials beside the manifest and sign both. Then the far side can answer, months later and with no network: what is this model, what was it made from, what data trained it, and which version of each package is it running with?</p>
'''))

S.append(dict(id="lab", toc="Integrity lab", h2="Try it: what each check catches", body='''
  <p>Choose what went wrong somewhere in the chain, then run the three checks on the far side: the signature, the file format and the bill of materials.</p>
  <div class="ctl">
   <label><input type="checkbox" id="sb"> a bit of the model changed after signing</label>
   <label><input type="checkbox" id="sk"> signed with an unknown key</label>
   <label><input type="checkbox" id="sp"> the model is a pickle file</label>
   <label><input type="checkbox" id="sq"> the 4-bit copy was made but not listed</label>
   <label><input type="checkbox" id="sd"> the publisher signed a poisoned model</label>
   <button id="sgo" class="pri">Check on the far side</button></div>
  <div class="res" id="sres" aria-live="polite"></div>
  <pre id="slog" class="small" style="max-height:16rem;overflow:auto"></pre>
  <ol class="try">
   <li>Tick only the poisoned model. Which check catches it? Which lesson would?</li>
   <li>Tick the pickle file. Does the signature mind? Which check stops it?</li>
   <li>Tick the unlisted 4-bit copy. Why does the bill of materials care, if the signature on the parent is fine?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: keys on small machines", body=f'''
  <ul>
   <li><b>Checking is cheap.</b> On our Xeon, verifying an Ed25519 signature took {E["verify_us"]} µs and hashing the model and config {E["hash_ms"]} ms. We did not measure on a board; hashing speed there depends mostly on its memory and storage speed, and a few-gigabyte model still hashes in seconds, not minutes.</li>
   <li><b>Only public keys go on devices.</b> A board in the field can be captured. It should hold the public key that checks updates, never a private key that could sign one.</li>
   <li><b>Keep the private key off any connected machine.</b> The model-signing project supports signing with keys held in hardware tokens (PKCS #11), so the key never sits in a file at all.</li>
   <li><b>Plan for a lost key.</b> With no network there is no online list of revoked keys. Decide in advance how a new public key reaches the devices, signed by an older key or carried by hand, and how they learn to stop trusting the old one.</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: the 2026 lists", body='''
  <ul>
   <li><b>OWASP LLM04 Supply Chain and LLM05 Data and Model Poisoning</b> (LLM Top 10, 2026), and <b>ASI04 Agentic Supply Chain Vulnerabilities</b> (Top 10 for Agentic Applications): this lesson’s controls are signatures, a bill of materials, data-only formats and testing the copy you run.</li>
   <li><b>MITRE ATLAS</b> (2026.10) names the attacks: AML.T0010 Supply Chain Compromise, including .003 Model Repository; AML.T0115 Publish Poisoned AI Artifacts; AML.T0011.000 Unsafe AI Artifacts, the pickle case; and AML.T0018.000 Poison AI Model. Its matching mitigations are AML.M0013 Code Signing, AML.M0014 Verify AI Artifacts and AML.M0025 Maintain AI Dataset Provenance.</li>
   <li><b>Fixed controls first.</b> A data-only format and a refused signature are hard stops. A scanner that looks inside pickle files for dangerous functions is a useful extra layer, but it is a filter: an attacker needs only one function the scanner forgot.</li>
   <li><b>Practise only on your own files.</b> Every attack here is a harmless print on your own test folder, with its fix beside it.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where you meet the same idea", body='''
  <ul>
   <li><b>Wax seals and signet rings.</b> Anyone could see the seal; only the ring’s owner could make it, and a broken seal showed the letter had been opened. It never proved the letter was true.</li>
   <li><b>Medicine boxes.</b> A tamper-evident seal says the box is as it left the factory; the printed ingredients and batch number say what is inside and where it was made. You need both, and neither says the medicine suits you.</li>
   <li><b>A car’s service book.</b> Each stamp records who worked on the car and what they changed. A car with gaps in the book is worth less, because nobody can say what happened in them.</li>
  </ul>
'''))

for _s in S: _s["body"] = _s["body"].replace("{STEPS}", STEPS)

ROUTE = [("Sign it", "Sections 1–3 · the supply chain, signatures, measured", ["why", "sign", "measured"]),
         ("What it does not prove", "Sections 4–5 · signed is not safe, new items", ["notsafe", "newitems"]),
         ("List and check it", "Sections 6–10, the quiz, then the notebook", ["bom", "lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["In the clock-arithmetic example, why can a forger not sign a changed file?", ["The new fingerprint would be far too big to sign", "Making the right s needs d, the private key", "The public key changes every time", "Clock arithmetic has no remainders"], 1, "Only the private key makes a signature that the public key accepts.",
   ["Fingerprints are made small first.", None, "It is fixed and shared.", "Remainders are the whole point."]],
  ["Why sign the manifest rather than each large file?", ["Its hashes vouch for every file", "Large files cannot be hashed at all", "Signing is slow for big data", "The public key is too short"], 0, "Change a file and its hash in the manifest stops matching.",
   [None, "Any file can be hashed.", "Signing a hash is the same speed.", "Key size is not the reason."]],
 ],
 "q2": [
  ["A signed folder holds a pickle that prints a line when loaded. What did verification say?", ["Refused, because pickle files cannot be signed", "Refused, because it held code", "Verified: the files were unchanged", "It deleted the pickle"], 2, "A signature checks sameness and origin, not content.",
   ["Any bytes can be signed.", "It never looks at content.", None, "Verifiers only read."]],
  ["What did torch.load do with that file in PyTorch 2.16 by default?", ["Ran it and printed the line, as plain pickle does", "Refused: print is not an allowed global", "Converted it to safetensors first", "Asked for a signature"], 1, "Weights-only loading is the default.",
   ["Only with weights_only=False.", None, "It converts nothing.", "It does not check signatures."]],
 ],
 "final": [
  ["What does a valid signature on a model folder prove?", ["The model is safe to run", "The model was tested", "The files are unchanged and the key’s owner published them", "Nothing at all"], 2, "Integrity and origin, not safety.",
   ["Owners can sign bad files.", "Testing is separate.", None, "It proves those two things."]],
  ["You quantise a signed F16 model to Q4_0. What about the old signature?", ["It covers both files", "It covers the new file if the names match", "It cannot vouch for the new file", "The new file inherits it automatically"], 2, "A converted model is a new item.",
   ["The hashes differ.", "Names are not hashes.", None, "Nothing is inherited."]],
  ["Which format can run code while it loads?", ["safetensors files, because the header is JSON", "pickle", "GGUF", "a plain manifest"], 1, "pickle stores rebuild instructions.",
   ["The header is parsed as data.", None, "GGUF is data only.", "A manifest is a list."]],
  ["What does SLSA Build L2 add over L1?", ["A hosted build service makes and signs the provenance", "The provenance exists at all, written by the person who ran the build", "The build machine is hardened against other builds", "The model is tested"], 0, "The builder cannot quietly edit the record.",
   [None, "That is L1.", "That is L3.", "SLSA is about builds, not testing."]],
  ["What should a drone in the field hold?", ["The private signing key, to sign its own updates", "Both keys, kept in one file", "No keys, since it is offline", "Only the public key that checks updates"], 3, "A captured device must not be able to sign.",
   ["A captured board could sign.", "Same problem.", "Then it cannot check updates.", None]],
  ["Why did 7 of 12 wheels need a person to read their licence?", ["They had no licence of any kind", "They gave only an older free-text field or a classifier, not an expression", "The schema check failed", "They were models"], 1, "Older metadata fields are free text.",
   ["They had one, in another field.", None, "The BOM passed.", "They were packages."]],
  ["A pickle scanner looks for dangerous functions. Why is it only an extra layer?", ["It is far too slow to run on files of any useful size", "It cannot read pickle files", "It needs a network", "One forgotten function gets through"], 3, "Filters miss; formats that cannot hold code do not.",
   ["Speed is not the issue.", "It reads them.", "It works offline.", None]],
  ["A publisher signed a poisoned model. Which check can catch it?", ["Testing the copy you will run", "The signature, checked with the public key", "The manifest", "The file format"], 0, "Only behaviour shows poison.",
   [None, "It verifies.", "It matches.", "Poisoned weights are still numbers."]],
 ],
}

STEPSJS = r'''
const SS=[['hash','Publisher: hash each file. weights.bin → e70e61e6…, config.json → 82d14f7d…',0,0],
 ['list','Publisher: write the manifest, the two names and hashes in one fixed order.',1,0],
 ['sign','Publisher: sign the manifest with the private key. Out comes a 64-byte signature.',2,0],
 ['carry','Carry the folder, the manifest and the signature across. The public key is already on the far side.',3,1],
 ['verify','Far side: hash the files again, rebuild the manifest, check the signature with the public key: verified.',4,1],
 ['flip','Now flip one bit of weights.bin on the way: its hash changes, the manifest changes, and the signature is refused.',4,2]];
function drawS(st,i){i=Math.max(0,Math.min(i,SS.length-1));const s=SS[i];let h='';
 h+=`<text x="20" y="22" style="font:600 12px var(--f-mono);fill:var(--mute)">PUBLISHER</text><text x="300" y="22" style="font:600 12px var(--f-mono);fill:var(--mute)">FAR SIDE</text>`;
 const box=(x,y,t,c)=>`<rect x="${x}" y="${y}" width="120" height="26" rx="5" style="fill:var(--card);stroke:var(--${c||'acc'})"/><text x="${x+60}" y="${y+17}" text-anchor="middle" style="font:12px var(--f-body);fill:var(--ink)">${t}</text>`;
 const L=['files + hashes','manifest','signature (private key)'];for(let j=0;j<=Math.min(s[2],2);j++)h+=box(20,40+j*40,L[j]);
 if(s[3]>=1){h+=`<line x1="150" y1="120" x2="290" y2="120" style="stroke:var(--mute);stroke-dasharray:5 4"/>`;h+=box(300,40,'public key');}
 if(s[2]>=4){h+=box(300,80,'rebuild manifest',s[3]===2?'hot':'acc');h+=`<text x="300" y="150" style="font:600 13px var(--f-body);fill:var(--${s[3]===2?'hot':'ok'})">${s[3]===2?'REFUSED: one bit changed':'verified'}</text>`;}
 return h}
AM.stepper('ssteps',{steps:SS.map(x=>[x[0],x[1],'']),draw:drawS});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
function go(){const B=$('sb').checked,K=$('sk').checked,P=$('sp').checked,Q=$('sq').checked,D=$('sd').checked;const log=[];
 const sig=!(B||K),fmt=!P,bom=!Q;
 log.push('signature: '+(sig?'verified'+(D?' (the publisher really did sign it)':'')+(P?' (pickle bytes sign like any others)':''):(K?'refused: this public key did not make it':'refused: weights.bin does not match the signed manifest')));
 log.push('file format: '+(P?'model.pkl is pickle: refuse it, or convert it on an isolated machine':'safetensors or GGUF: data only, reading runs nothing'));
 log.push('bill of materials: '+(Q?'the 4-bit file’s hash is not listed: no parent, no record of who made it':'every model file listed, with its parent'));
 if(D&&sig&&fmt&&bom)log.push('\nAll three checks pass, and the model is still poisoned. Integrity checks prove who and unchanged. Only testing the copy you run (Lesson 81) can show bad behaviour.');
 const ok=sig&&fmt&&bom;$('sres').innerHTML=`<div><span>Signature</span><b>${sig?'pass':'stop'}</b></div><div><span>Format</span><b>${fmt?'pass':'stop'}</b></div><div><span>Bill of materials</span><b>${bom?'pass':'stop'}</b></div><div><span>Safe to run</span><b>${ok?(D?'not shown':'test it next'):'no'}</b></div>`;
 $('slog').textContent=log.join('\n')}
['sb','sk','sp','sq','sd'].forEach(i=>$(i).oninput=go);$('sgo').onclick=go;go();
'''

LESSON = dict(
    num=77, slug="77-supply-chain", stage=12, stage_name="Edge and secure deployment", concept="supplychain",
    title="Supply-chain integrity", short="Supply-chain integrity",
    lede="A hash shows a file arrived unchanged; it cannot show who made it or what from. You will sign a model folder and verify it with no network, see a signed file still run code, and write a bill of materials that a schema checker accepts.",
    minutes=50, needs="needs Lesson 76",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-77-supply-chain.ipynb",
    nb_note="Everything runs in the browser version; the first start downloads Python and the cryptography library, so give it a minute.",
    nb_intro="Now build it yourself: sign and verify a model folder, watch a signed pickle run code, write and read a weights-only file, and check a bill of materials.",
    keyterms=[("digital-signature", "digital signature"), ("supply-chain-attack", "supply-chain attack"), ("ai-bom", "AI bill of materials"), ("weights-only-format", "weights-only format")],
    prev=("Lesson 76 · Air-gapped deployment", "Carry it across and check it.", "../76-air-gapped-deploy/"),
    next=("Lesson 78 · Hardening and access control", "Limit what the agent can touch.", "../78-hardening/"),
    next_text="A trusted model can still be fooled into a harmful tool call. Lesson 78 limits what the agent’s process can reach at all: its own user, no network, rationed resources, and a role for every tool.",
    read=f'The <a href="{SLSA}threats-overview">SLSA threats overview</a> and its <a href="{SLSA}build-track-basics">Build track levels</a>; then the <a href="{CDX}">CycloneDX page on AI models and model cards</a> and the <a href="{ST}">safetensors README</a>.',
)

CHEAT = dict(
    lede="What a signature proves and what it does not, why pickle is dangerous, and what goes in an AI bill of materials. Prints on one sheet.",
    key_aria="sign a manifest with a private key, verify with a public key; a signature proves integrity and origin, not safety; use data-only formats; list every model file and its parent",
    key=[(None, "sign(private, manifest)", "Verify", "verify(public, manifest, sig)"), ("Proves", "unchanged + who", "Not", "safe or tested")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A <a href="../../../glossary/#digital-signature">digital signature</a> on the manifest proves every file is unchanged and who published it. It never proves the model is safe. Load only a <a href="../../../glossary/#weights-only-format">weights-only format</a>, list every model file and its parent in an <a href="../../../glossary/#ai-bom">AI bill of materials</a>, and test the copy you run.</p>'),
     dict(h="Toy signature", body='<table><tr><td>public key</td><td class="eq">n = 33, e = 3</td></tr><tr><td>private key</td><td class="eq">d = 7</td></tr><tr><td>sign h = 4</td><td class="eq">4⁷ mod 33 = 16</td></tr><tr><td>verify</td><td class="eq">16³ mod 33 = 4 ✓</td></tr></table>'),
     dict(h="Measured", body=f'<table><tr><td>Ed25519 sign</td><td class="eq">{E["sign_us"]} µs</td></tr><tr><td>Ed25519 verify</td><td class="eq">{E["verify_us"]} µs</td></tr><tr><td>signature / key</td><td class="eq">64 / 32 bytes</td></tr><tr><td>signed pickle</td><td class="eq">verified, ran</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>Converted and merged weights are new items.</li><li>torch.load(weights_only=False) runs code.</li><li>Only public keys on devices.</li><li>Scanners are an extra layer.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>sig = key.sign(manifest_bytes)            # publisher, private key\npub.verify(sig, manifest_bytes)           # far side; raises InvalidSignature if anything changed\nmodel_signing sign key model --private_key k.pem --signature model.sig</code></pre>'),
    ])

NB_TOP = ("This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Every cell runs in the browser lab; the attack is a harmless print on your own files.")
NOTEBOOK = [
 ("md", "## 0. Set up"),
 ("code", NB("c0")),
 ("md", "## 1. A model folder and its manifest"),
 ("code", NB("c1")),
 ("md", "## 2. Sign the manifest, verify it, and tamper with it"),
 ("code", NB("c2")),
 ("md", "## 3. Signed is not safe: a pickle that runs code"),
 ("code", NB("c3")),
 ("md", "## 4. The fix: a weights-only file"),
 ("code", NB("c4")),
 ("md", "## 5. A converted model is a new item, and a bill of materials"),
 ("code", NB("c5")),
 ("md", "## Try changing this\n\n- Sign the bill of materials too, and make `verify` check it beside the manifest.\n- Change `load_st` so it refuses a header whose `data_offsets` run past the end of the file, or overlap. A data-only format still needs careful reading.\n- Merge two weight matrices (their average) and add the result to the bill of materials with both parents in `pedigree.ancestors`."),
]
from lessonkit import add_your_turns
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l77_yt.py"))

F = "../lessons/77-supply-chain/"
TERMS = [
 dict(id="digital-signature", name="Digital signature", also="signing, Ed25519, code signing", defn="A short value made from a message with a private key, which anyone holding the matching public key can check; any change to the message makes the check fail.",
      phys=f"Ed25519 on our manifest: {E['sign_us']} µs to sign, {E['verify_us']} µs to verify, a 64-byte signature and a 32-byte public key; one flipped bit in the model was refused.", first=(F + "#sign", "Lesson 77 · 2 Sign it"), rel=["manifest", "supply-chain-attack", "provenance"]),
 dict(id="supply-chain-attack", name="Supply-chain attack", also="supply chain compromise, poisoned artifact", defn="An attack on something a system is built from, such as a package, a model file, a dataset or a build machine, rather than on the system itself.",
      phys="SLSA lists the links from A to I, from a dishonest producer to a look-alike package name; MITRE ATLAS calls it AML.T0010 Supply Chain Compromise.", first=(F + "#why", "Lesson 77 · 1 Who made it?"), rel=["digital-signature", "ai-bom"]),
 dict(id="ai-bom", name="AI bill of materials", also="AI-BOM, ML-BOM, CycloneDX", defn="A list of what an AI system is made of: each model with its hashes and parent, the datasets it was trained on, and each package with its version and licence.",
      phys=f"Ours for the Lesson 76 bundle: {AB['components']} components, {AB['bytes']:,} bytes, valid against the CycloneDX 1.7 schema.", first=(F + "#bom", "Lesson 77 · 6 Bill of materials"), rel=["provenance", "manifest"]),
 dict(id="weights-only-format", name="Weights-only format", also="safetensors, GGUF, safe serialisation", defn="A model file format that holds only a header and numbers, so loading it cannot run code, unlike Python’s pickle.",
      phys="A signed pickle verified and still ran its code when loaded; the same weights in the safetensors layout loaded by parsing JSON and copying numbers.", first=(F + "#notsafe", "Lesson 77 · 4 Signed is not safe"), rel=["digital-signature", "supply-chain-attack"]),
]
