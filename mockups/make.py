from content import page
COMMON = """
.shell{display:grid;grid-template-columns:272px minmax(0,1fr) 220px;gap:40px;max-width:1720px;margin:0 auto;padding:0 32px}
.side{position:sticky;top:76px;align-self:start;height:calc(100vh - 96px);overflow:auto;padding:24px 0;font-size:14px}
.side ol{list-style:none;margin:0 0 18px;padding:0}.side li a{display:block;padding:6px 10px;border-radius:8px;text-decoration:none}
.side li ol{margin:4px 0 6px 12px;padding-left:10px}.side .soon{padding:6px 10px;opacity:.55}
.sh{font-size:11.5px;letter-spacing:.08em;text-transform:uppercase;margin:6px 10px 8px}
main{padding:36px 0 80px;max-width:860px}
.rail{position:sticky;top:76px;align-self:start;padding:36px 0;font-size:13.5px}.rail ol{list-style:none;padding:0;margin:0 0 20px}.rail li{padding:5px 0 5px 12px}
.rh{font-size:11.5px;letter-spacing:.08em;text-transform:uppercase;margin-bottom:8px}
.top{position:sticky;top:0;z-index:5;display:flex;align-items:center;gap:24px;height:60px;padding:0 32px}
.brand{display:flex;align-items:center;gap:10px;font-weight:650;text-decoration:none;margin-right:auto}.logo{width:26px;height:26px;border-radius:8px;display:inline-block}
.top nav{display:flex;gap:4px}.top nav a{padding:8px 12px;border-radius:999px;text-decoration:none;font-size:14.5px}
.search{display:flex;align-items:center;gap:40px;padding:8px 10px 8px 14px;border-radius:10px;font:inherit;font-size:14px;cursor:pointer}
kbd{font:12px 'Geist Mono',monospace;padding:2px 6px;border-radius:5px}
.lh{padding:40px 0 28px}.crumb{font-size:13px;margin-bottom:10px}h1{margin:0 0 14px;line-height:1.04}.lede{font-size:19px;max-width:62ch;margin:0 0 22px}
.acts{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.btn{padding:11px 18px;border-radius:999px;text-decoration:none;font-weight:600;font-size:15px}
.prog{width:140px;height:6px;border-radius:9px;margin-left:16px;overflow:hidden}.prog i{display:block;height:100%}.pt{font-size:13px}
section{padding-top:24px}h2{display:flex;gap:14px;align-items:baseline;margin:0 0 14px}.n{font-size:.6em}
p{font-size:17px;line-height:1.7;max-width:68ch}
.lab{margin:26px -60px 22px;border-radius:18px;overflow:hidden}.labh{display:flex;gap:10px;align-items:center;padding:14px 20px;font-weight:650}
.tag{font:600 11px 'Geist Mono',monospace;letter-spacing:.08em;text-transform:uppercase;padding:3px 8px;border-radius:6px}
.labb{display:grid;grid-template-columns:230px minmax(0,1fr);gap:24px;padding:20px}.ctl label{display:block;font-size:13px;margin-top:10px}.ctl input{width:100%}.ctl output{font:14px 'Geist Mono',monospace}
.labb svg{width:100%;grid-row:span 2}.res{display:grid;grid-template-columns:1fr 1fr;gap:10px;grid-column:1}.res div{padding:10px 12px;border-radius:10px}.res span{display:block;font-size:12px}.res b{font:600 15px 'Geist Mono',monospace}
svg .t{font:500 12px Geist,Inter}svg .th{font:700 12px Geist,Inter}svg .m{font:600 12px 'Geist Mono'}svg .ring{fill:none;stroke-width:1.2}svg .q{stroke-width:3.5}
"""
A = COMMON + """
body{background:#fbfaf7;color:#16181d;font-family:Inter,sans-serif}
.top{background:#fbfaf7e6;border-bottom:1px solid #e7e3da;backdrop-filter:blur(10px)}.logo{background:#16181d}.brand b{color:#c1121f}
.top nav a{color:#4f5866}.search{background:#fff;border:1px solid #e1ddd3;color:#6b7280}kbd{background:#f1eee7;border:1px solid #e1ddd3}
.side a{color:#4f5866}.side .cur>a{color:#16181d;font-weight:650}.side .on a{background:#f1eee7;color:#16181d}.sh{color:#8a8f98}
h1,h2{font-family:Literata,serif;font-weight:600;letter-spacing:-.015em}h1{font-size:58px}h2{font-size:34px}.n{color:#c1121f;font-family:Inter}.crumb,.pt,.lede{color:#4f5866}
.btn{border:1px solid #d6d1c6;color:#16181d;background:#fff}.btn.pri{background:#16181d;color:#fff;border-color:#16181d}.prog{background:#ebe7de}.prog i{background:#c1121f}
.lab{background:#fff;border:1px solid #e7e3da;box-shadow:0 1px 2px #0000000a,0 12px 32px #00000010}.labh{border-bottom:1px solid #eeeae2}.tag{background:#fbe8ea;color:#c1121f}
.res div{background:#f6f4ef}.res span{color:#6b7280}svg .t,svg .th,svg .m{fill:#16181d}svg .ring{stroke:#e1ddd3}svg .k1,svg .k2,svg .b{fill:#0b4f8a}svg .k2{opacity:.35}svg .q{stroke:#c1121f}
.rail{color:#6b7280}.rail .on{color:#16181d;border-left:2px solid #c1121f;font-weight:600}.rail li{border-left:2px solid #e7e3da}.rh{color:#8a8f98}
"""
B = COMMON + """
body{background:#07090f;color:#e7ebf3;font-family:Geist,Inter,sans-serif;background-image:radial-gradient(900px 500px at 70% -10%,#3b2bff33,transparent 60%),radial-gradient(700px 420px at 10% 0%,#00e1ff22,transparent 60%),linear-gradient(#ffffff06 1px,transparent 1px),linear-gradient(90deg,#ffffff06 1px,transparent 1px);background-size:auto,auto,48px 48px,48px 48px}
.top{background:#07090fcc;border-bottom:1px solid #ffffff14;backdrop-filter:blur(14px)}.logo{background:linear-gradient(135deg,#00e1ff,#7c5cff)}.brand b{background:linear-gradient(90deg,#5ee7ff,#a78bff);-webkit-background-clip:text;color:transparent}
.top nav a{color:#9aa4b8}.search{background:#ffffff0d;border:1px solid #ffffff1f;color:#9aa4b8}kbd{background:#ffffff14;border:1px solid #ffffff24;color:#cfd6e4}
.side a{color:#9aa4b8}.side .cur>a{color:#fff;font-weight:600}.side .on a{background:linear-gradient(90deg,#5ee7ff1f,transparent);color:#fff;box-shadow:inset 2px 0 #5ee7ff}.sh{color:#6b7591}
h1,h2{font-family:Geist,Inter;font-weight:650;letter-spacing:-.035em}h1{font-size:64px;background:linear-gradient(180deg,#fff,#b7c3dc);-webkit-background-clip:text;color:transparent}h2{font-size:34px}.n{font-family:'Geist Mono';color:#5ee7ff;font-size:.5em}.crumb{font-family:'Geist Mono';color:#5ee7ff;letter-spacing:.04em}.pt,.lede{color:#aab3c5}
.btn{border:1px solid #ffffff24;color:#e7ebf3;background:#ffffff0a}.btn.pri{background:linear-gradient(90deg,#00d2ff,#7c5cff);color:#05070c;border:0;box-shadow:0 0 24px #4fd8ff55}.prog{background:#ffffff14}.prog i{background:linear-gradient(90deg,#00e1ff,#a78bff)}
.lab{background:linear-gradient(180deg,#ffffff0d,#ffffff05);border:1px solid #ffffff1f;box-shadow:0 0 0 1px #00e1ff10,0 30px 80px #000a;backdrop-filter:blur(8px)}.labh{border-bottom:1px solid #ffffff14}.tag{background:#00e1ff1f;color:#5ee7ff}
.res div{background:#ffffff0a;border:1px solid #ffffff14}.res span{color:#8892a6}svg .t,svg .th,svg .m{fill:#e7ebf3}svg .ring{stroke:#ffffff26}svg .k1,svg .k2,svg .b{fill:#5ee7ff}svg .k2{opacity:.4}svg .q{stroke:#ff5ea8}
.rail{color:#7f8aa1}.rail .on{color:#fff;border-left:2px solid #5ee7ff}.rail li{border-left:2px solid #ffffff14}.rh{color:#6b7591}p b{color:#fff}
"""
C = COMMON + """
body{background:#f6f8fb;color:#0d1420;font-family:Geist,Inter,sans-serif;background-image:linear-gradient(#0b4f8a0d 1px,transparent 1px),linear-gradient(90deg,#0b4f8a0d 1px,transparent 1px);background-size:24px 24px}
.top{background:#f6f8fbe6;border-bottom:1px solid #d5dde8;backdrop-filter:blur(10px)}.logo{background:#0d1420;box-shadow:3px 3px 0 #ff4d2e}.brand b{color:#ff4d2e}
.top nav a{color:#4a5568;font-family:'Geist Mono';font-size:13px;text-transform:uppercase;letter-spacing:.05em}.search{background:#fff;border:1px solid #c7d2e0;color:#4a5568}kbd{background:#eef2f7;border:1px solid #c7d2e0}
.side{border-right:1px dashed #c7d2e0}.side a{color:#4a5568}.side .cur>a{color:#0d1420;font-weight:650}.side .on a{background:#1a5cff14;color:#1a5cff;border-radius:4px}.sh{font-family:'Geist Mono';color:#1a5cff}
h1,h2{font-family:Geist;font-weight:700;letter-spacing:-.04em}h1{font-size:62px}h2{font-size:32px}.n{font-family:'Geist Mono';color:#ff4d2e;font-size:.55em}.crumb{font-family:'Geist Mono';text-transform:uppercase;letter-spacing:.06em;color:#1a5cff}.pt,.lede{color:#4a5568}
.btn{border:1.5px solid #0d1420;color:#0d1420;background:#fff;border-radius:6px}.btn.pri{background:#1a5cff;color:#fff;border-color:#1a5cff;box-shadow:3px 3px 0 #0d1420}.prog{background:#dbe3ee;border-radius:2px}.prog i{background:#ff4d2e}
.lab{background:#fff;border:1.5px solid #0d1420;border-radius:6px;box-shadow:6px 6px 0 #1a5cff22}.labh{border-bottom:1.5px solid #0d1420;font-family:'Geist Mono';text-transform:uppercase;font-size:13px;letter-spacing:.05em}.tag{background:#ff4d2e;color:#fff}
.res div{background:#f1f5fa;border:1px solid #d5dde8;border-radius:4px}.res span{color:#4a5568}svg .t,svg .th,svg .m{fill:#0d1420}svg .ring{stroke:#c7d2e0;stroke-dasharray:3 3}svg .k1,svg .k2,svg .b{fill:#1a5cff}svg .k2{opacity:.35}svg .q{stroke:#ff4d2e}
.rail{color:#4a5568}.rail .on{color:#1a5cff;border-left:2px solid #1a5cff;font-weight:600}.rail li{border-left:2px solid #d5dde8}.rh{font-family:'Geist Mono';color:#1a5cff}
"""
for n, css in (("a", A), ("b", B), ("c", C)):
    open(f"{n}.html", "w").write(page(n.upper(), css))
print("ok")
