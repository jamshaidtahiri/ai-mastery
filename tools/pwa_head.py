"""Make sure every course page links the web app manifest and the touch icon (offline and
installable on Android, modernise plan D4). Idempotent; run by site_update.py."""
import glob, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
n = 0
for p in glob.glob(os.path.join(ROOT, "**", "*.html"), recursive=True):
    rel = os.path.relpath(p, ROOT)
    if rel.startswith(("lab", "jupyterlite", "tools", "_site", "node_modules")): continue
    s = open(p).read()
    if 'rel="manifest"' in s: continue
    m = re.search(r'<link rel="icon" href="([^"]*)assets/icon\.svg" type="image/svg\+xml">\n?', s)
    if not m: continue
    P = m.group(1)
    add = f'<link rel="manifest" href="{P}manifest.webmanifest">\n<link rel="apple-touch-icon" href="{P}assets/apple-touch-icon.png">\n'
    s = s[:m.end()] + ("" if m.group(0).endswith("\n") else "\n") + add + s[m.end():]
    open(p, "w").write(s); n += 1
print(f"pwa head: {n} pages updated")
