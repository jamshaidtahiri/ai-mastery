"""A bill of materials for the bundle, in CycloneDX 1.7 JSON, written by hand and checked against the official JSON schema."""
import json, hashlib, os, zipfile, glob, uuid, sys
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
comps = []
comps.append({"type": "machine-learning-model", "bom-ref": "model-charlm-q4_0", "name": "course-charlm-shakespeare", "version": "q4_0",
  "hashes": [{"alg": "SHA-256", "content": sha("model/charlm-q4_0.gguf")}],
  "pedigree": {"ancestors": [{"type": "machine-learning-model", "name": "course-charlm-shakespeare", "version": "f16",
                              "hashes": [{"alg": "SHA-256", "content": sha("/home/user/s6/l35/charlm-f16.gguf")}]}],
               "notes": "Quantised from the F16 file with llama.cpp's quantiser (llama-cpp-python 0.3.38), type Q4_0."},
  "modelCard": {"modelParameters": {"approach": {"type": "supervised"}, "task": "text-generation", "architectureFamily": "transformer",
                                     "modelArchitecture": "Llama-type, 4 layers, 128 wide, character vocabulary of 65",
                                     "datasets": [{"ref": "data-tinyshakespeare"}]},
                "considerations": {"useCases": ["course examples only"], "technicalLimitations": ["writes Shakespeare-like text; knows nothing else"]}}})
comps.append({"type": "data", "bom-ref": "data-tinyshakespeare", "name": "Tiny Shakespeare", "data": [{"type": "dataset", "name": "Tiny Shakespeare",
  "contents": {"url": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"}, "description": "About 1.1 million characters of Shakespeare's plays (public domain)."}]})
for w in sorted(glob.glob("/home/user/s12/l76/bundle/wheels/*.whl")):
    z = zipfile.ZipFile(w); meta = z.read([n for n in z.namelist() if n.endswith("METADATA")][0]).decode().splitlines()
    get = lambda k: next((l.split(": ", 1)[1] for l in meta if l.startswith(k + ": ")), None)
    lic = get("License-Expression")
    c = {"type": "library", "name": get("Name"), "version": get("Version"), "purl": f"pkg:pypi/{get('Name').lower()}@{get('Version')}",
         "hashes": [{"alg": "SHA-256", "content": sha(w)}]}
    cls = [l.split(" :: ")[-1] for l in meta if l.startswith("Classifier: License ::")]
    if lic: c["licenses"] = [{"expression": lic}]
    elif get("License") and len(get("License")) < 40: c["licenses"] = [{"license": {"name": get("License")}}]
    elif cls: c["licenses"] = [{"license": {"name": cls[0]}}]
    comps.append(c)
bom = {"bomFormat": "CycloneDX", "specVersion": "1.7", "serialNumber": "urn:uuid:" + str(uuid.uuid5(uuid.NAMESPACE_URL, "ai-mastery/l77")), "version": 1,
       "metadata": {"component": {"type": "application", "name": "drone-workshop-fault-reader", "version": "1.0"}}, "components": comps}
open("aibom.cdx.json", "w").write(json.dumps(bom, indent=1))
from cyclonedx.validation.json import JsonStrictValidator
from cyclonedx.schema import SchemaVersion
err = JsonStrictValidator(SchemaVersion.V1_7).validate_str(json.dumps(bom))
print("valid CycloneDX 1.7:", err is None, "" if err is None else str(err)[:300])
print(len(comps), "components,", os.path.getsize("aibom.cdx.json"), "bytes;", sum("licenses" not in c for c in comps if c["type"] == "library"), "libraries with no licence expression")
json.dump(dict(valid=err is None, components=len(comps), bytes=os.path.getsize("aibom.cdx.json"), no_licence=[c["name"] for c in comps if c["type"] == "library" and "licenses" not in c]), open("aibom.json", "w"))
