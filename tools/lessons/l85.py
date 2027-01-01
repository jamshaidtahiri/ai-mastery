"""Lesson 85 · Backend, API, UI and authentication.
Experiment (Intel Xeon 2.10 GHz, 4 cores, Python 3.13 standard library; app in l85_app_ref.py, measurements l85_ref.py, results
l85_results.json). Password hashing, median time for one hash: SHA-256 once 0.45 microseconds; PBKDF2-HMAC-SHA256 600,000 rounds 172 ms;
scrypt N = 2^17, r = 8, p = 1 (128 MiB) 391 ms; Argon2id 19 MiB, 2 passes, 1 lane (argon2-cffi 25.1.0, MIT) 23.7 ms. Tokens: HMAC-SHA256
signed, 15 minutes; good accepted, expired, forged body, bad signature and garbage refused. Clearance (Lessons 31 to 50 restricted, a
reader with clearance 0, 60 questions): no filter 42 restricted citations, 14 of 21 restricted-lesson questions answered with their words;
filter after search 0 leaks, 11 of 21 refused; filter inside search 0, 10 refused; open-lesson questions with the words 23 / 24 / 24 of 39.
12 status tests (401 x 5, 200 x 2, 403, 413, 400, 404, 429) all as expected; 20 asks in one second: 5 x 200, 15 x 429, then 200 a second later.
Real ThreadingHTTPServer on 127.0.0.1: sign-in median 396 ms (scrypt); ask p50 2.34 ms, p95 2.93 ms with 1 client; 13.57 / 19.5 ms with 8,
316 asks a second; all 200.
Sources: OWASP Password Storage Cheat Sheet (Argon2id m = 19 MiB, t = 2, p = 1; scrypt N = 2^17, r = 8, p = 1; PBKDF2-HMAC-SHA256 600,000 if
FIPS is required); FastAPI 0.170.9 (MIT) and uvicorn 0.58.0 (BSD-3-Clause) on PyPI, Jan 1 2027, named only.
Reading: Huyen, Designing Machine Learning Systems, chapter 7 (deployment) and chapter 10 (infrastructure)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lessonkit import stepper_html, quizbox, add_your_turns
from lessons import s13common as K

HERE = os.path.dirname(__file__)
G = "../../glossary/#"
R = json.load(open(os.path.join(HERE, "l85_results.json")))
HM = R["hash_ms"]; CL = R["clearance"]; LT = R["latency"]; TS = R["tests"]
OWASP = "https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html"
FAPI = "https://pypi.org/project/fastapi/"
PB, SC, AR = "PBKDF2-HMAC-SHA256, 600,000 rounds", "scrypt, N = 2^17, r = 8, p = 1 (128 MiB)", "Argon2id, 19 MiB, 2 passes, 1 lane"

S = []
S.append(dict(id="why", toc="From script to service", h2="From a script to a service", body=f'''
  <p>So far the system ran in a notebook for one person. A service runs on a machine that several people reach over a network, each allowed to see different things. That needs four parts: an <a href="{G}web-api">API</a> that takes requests and returns answers, a page to type questions into, a way to know who is asking (authentication), and rules for what each person may do (authorisation). A library counter is the picture: the desk answers requests, the card proves who you are, and the card’s colour decides which shelves you may borrow from.</p>
  <p>We build it with Python’s standard library only, so it runs on an air-gapped machine with nothing to install. Most teams use a framework such as <a href="{FAPI}">FastAPI</a> (MIT licence) for the same job; the ideas below carry over one for one. The whole service is one function, <code>handle(method, path, headers, body)</code>, which returns a status code and a reply, so every rule can be tested without a network.</p>
'''))

S.append(dict(id="passwords", toc="Storing passwords", h2="Storing passwords so a stolen file is not enough", body=f'''
  <p>Never store a password, and never store a plain hash of one. If the user file is stolen, an attacker tries millions of guesses against it, so each guess must be expensive. <a href="{G}password-hashing">Password hashing</a> functions are slow on purpose, and the memory-hard ones also need a lot of memory per guess, which makes graphics cards far less useful to an attacker. A random salt per user stops one guess being tried against every account at once. The <a href="{OWASP}">OWASP Password Storage Cheat Sheet</a> recommends Argon2id with 19 MiB, two passes and one lane; if that is not available, scrypt with N = 2<sup>17</sup>, r = 8, p = 1; PBKDF2 with 600,000 rounds only where FIPS approval is required. One hash on this machine:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>function</th><th>one hash</th><th>guesses a second, one core</th></tr></thead><tbody>
   <tr><td>SHA-256 once (never for passwords)</td><td class="num">{R["sha256_us"]} µs</td><td class="num">about {int(1e6 / R["sha256_us"]):,}</td></tr>
   <tr><td>PBKDF2-HMAC-SHA256, 600,000 rounds</td><td class="num">{HM[PB]:.0f} ms</td><td class="num">about {1000 / HM[PB]:.1f}</td></tr>
   <tr><td>scrypt, N = 2<sup>17</sup>, r = 8, p = 1 (128 MiB)</td><td class="num">{HM[SC]:.0f} ms</td><td class="num">about {1000 / HM[SC]:.1f}</td></tr>
   <tr><td>Argon2id, 19 MiB, 2 passes, 1 lane (argon2-cffi {R["argon2_cffi"]}, MIT)</td><td class="num">{HM[AR]:.1f} ms</td><td class="num">about {1000 / HM[AR]:.0f}</td></tr>
  </tbody></table></div>
  <p>The worked example: a 4-word passphrase from a 2,000-word list has 2,000<sup>4</sup> = 1.6 × 10<sup>13</sup> choices. At about 2.2 million SHA-256 guesses a second, trying every choice takes about 83 days on one core; at {1000 / HM[SC]:.1f} scrypt guesses a second it takes about 195,000 years. On average an attacker finds it halfway, so halve both. We use scrypt because it is in Python’s standard library; Argon2id needs a package. Either way a sign-in costs the server real time and memory: {LT["login_ms_median"]:.0f} ms and 128 MiB here.</p>
'''))

STEPS = stepper_html("tksteps", "Worked example: a signed session token",
    "Sign in once, then send a token with every request. Press Play to watch a forged one fail.", "Step-through of an HMAC session token", viewbox="0 0 420 300")
S.append(dict(id="tokens", toc="Session tokens", h2="Sessions: prove who you are on every request", body=f'''
  <p>Checking a password on every question would cost {LT["login_ms_median"]:.0f} ms each time. Instead, sign-in returns a <a href="{G}session-token">session token</a>: the user’s name and an expiry time, signed with HMAC-SHA256 (Lesson 80) using a key only the server holds. Each request sends it in the <code>Authorization: Bearer …</code> header. The server recomputes the signature and compares it in constant time, so timing does not reveal how many characters matched.</p>
  {STEPS}
  <p>Tested: a good token is accepted; an expired one, one whose body was changed to another user, one with a bad signature and plain garbage are all refused. Sending the token in a header rather than a cookie means another site cannot make the browser send it (no cross-site request forgery), but the page must keep it in memory only, never in a link.</p>
  {quizbox("q1")}
'''))

def crow(m, lab):
    c = CL[m]; return f'<tr><td>{lab}</td><td class="num">{c["leaked_citations"]}</td><td class="num">{c["restricted"][1]} of {c["restricted"][0]}</td><td class="num">{c["restricted"][2]}</td><td class="num">{c["open"][1]} of {c["open"][0]}</td></tr>'
S.append(dict(id="roles", toc="Roles and clearance", h2="Who may see what: roles and clearance", body=f'''
  <p>Roles decide actions (Lesson 78’s <a href="{G}rbac">role-based access control</a>): a reader may ask, an admin may also read the audit page. Clearance decides documents: in this exercise Lessons 31 to 50 are marked restricted, and a reader may only see Lessons 1 to 30. Where you apply the clearance rule matters. A reader asked all 60 questions:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>where the filter is</th><th>restricted chunks cited</th><th>restricted questions answered with their words</th><th>restricted questions refused</th><th>open questions answered with their words</th></tr></thead><tbody>
   {crow("no filter", "nowhere")}{crow("after search", "drop restricted chunks after the top 5")}{crow("inside search", "inside the search: only allowed chunks are ranked")}
  </tbody></table></div>
  <p>With no filter the reader saw restricted text {CL["no filter"]["leaked_citations"]} times. Both filters stopped every leak and refused most restricted questions with “the sources I can show you do not cover that”. Filtering inside the search keeps all five places for allowed chunks, so it refused one question fewer here; on a collection where most matches are restricted, filtering afterwards can leave nothing. The refusal rule here is Lesson 83’s, chosen on these same questions, so the refusal counts are optimistic. Never leave the filter to the model (“do not mention restricted documents”): a prompt is not a lock. One subtle leak remains: the word-rarity table was built from all 50 lessons, so a word’s rarity hints that restricted text uses it. A strict system keeps one index per clearance level.</p>
'''))

def trow(t): return f'<tr><td>{t["case"]}</td><td class="num">{t["want"]}</td><td class="num">{t["got"]}</td></tr>'
S.append(dict(id="limits", toc="Limits and status codes", h2="Limits, status codes and tests", body=f'''
  <p>Each refusal has its own <a href="{G}http-status">status code</a>, so a client knows what to do next: 401 sign in, 403 you may not, 413 send less, 429 slow down. A <a href="{G}token-bucket">token bucket</a> per user allows 2 asks a second with bursts of 5, which protects the model from one busy user. Every rule has a test, run on <code>handle</code> with no network:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>case</th><th>expected</th><th>got</th></tr></thead><tbody>{"".join(trow(t) for t in TS)}</tbody></table></div>
  <p>The order of the checks matters, because each one protects the next: first the body size (over {2000:,} bytes gets 413 before anything is read), then the page and sign-in routes, then the token (401), then the user’s bucket (429), then the role for the route (403). Two limits are worth saying plainly. The bucket is per signed-in user, so it does not protect sign-in itself: every attempt costs {LT["login_ms_median"]:.0f} ms and 128 MiB, and our service has no limit there. A real one needs a bucket per client address on sign-in and a cap on how many password hashes run at once (two, say). And a signed token cannot be withdrawn before it expires, 15 minutes after sign-in here; the only way to cut one person off sooner is to keep a short list of withdrawn tokens and check it, or to change the key, which signs everyone out.</p>
  <p>All {len(TS)} passed. Unknown users cost the same scrypt work as known ones, so sign-in time does not reveal which names exist. The page shows answers with <code>textContent</code>, never <code>innerHTML</code>, so a passage containing <code>&lt;script&gt;</code> is displayed as text and never run: the answer text comes from documents, and documents can be written by anyone.</p>
  {quizbox("q2")}
'''))

S.append(dict(id="serve", toc="A real server", h2="A real server and its latency", body=f'''
  <p>The same <code>handle</code> wrapped in Python’s <code>ThreadingHTTPServer</code>, on this machine’s own network address (127.0.0.1), with 300 questions from one client and 400 from eight at once:</p>
  <div class="scroll-x"><table class="wtab"><thead><tr><th>request</th><th>p50</th><th>p95</th></tr></thead><tbody>
   <tr><td>sign in (scrypt)</td><td class="num">{LT["login_ms_median"]:.0f} ms (median)</td><td class="num">–</td></tr>
   <tr><td>ask, 1 client</td><td class="num">{LT["ask_1_client"]["p50"]} ms</td><td class="num">{LT["ask_1_client"]["p95"]} ms</td></tr>
   <tr><td>ask, 8 clients at once</td><td class="num">{LT["ask_8_clients"]["p50"]} ms</td><td class="num">{LT["ask_8_clients"]["p95"]} ms</td></tr>
  </tbody></table></div>
  <p>Eight clients together got {LT["ask_8_clients"]["per_second"]:.0f} answers a second; each waited longer because Python runs one thread’s code at a time. With a real model the answer step takes seconds, not milliseconds, so the queue and the rate limit matter more than the server code. Serving on 127.0.0.1 keeps it on the machine; to serve a network, put it behind HTTPS (a reverse proxy such as nginx with a certificate from your own authority on an air-gapped site).</p>
'''))

S.append(dict(id="lab", toc="Access lab", h2="Try it: send requests", body='''
  <p>The service’s rules, run in your browser. Choose who sends the request, what token they send and what they ask for, and see the status code the service returns.</p>
  <div class="ctl"><label for="au">User</label><select id="au"><option value="reader">reader (clearance 0)</option><option value="analyst">analyst (clearance 1)</option><option value="admin">admin</option></select>
   <label for="at">Token</label><select id="at"><option value="good">valid</option><option value="none">none</option><option value="expired">expired</option><option value="forged">body changed</option></select>
   <label for="ap">Request</label><select id="ap"><option value="ask">ask</option><option value="audit">audit page</option><option value="big">ask, 5,000 bytes</option></select>
   <button id="ago" class="pri">Send</button><button id="aburst">Send 20 at once</button></div>
  <div class="res" id="ares" aria-live="polite"></div>
  <ol class="try">
   <li>Which request gets 403, and for whom?</li>
   <li>Send 20 at once, then one more straight after. When does the bucket let you in again?</li>
   <li>Which is checked first, the body size or the token? Why does the order matter?</li>
  </ol>
'''))

S.append(dict(id="edge", toc="Edge corner", h2="Edge corner: a service on a small board", body=f'''
  <ul>
   <li><b>Measured here (Intel Xeon 2.10 GHz, 4 cores).</b> The service code added about {LT["ask_1_client"]["p50"]} ms an ask; sign-in cost {LT["login_ms_median"]:.0f} ms and 128 MiB, nearly all of it scrypt.</li>
   <li><b>Memory-hard hashing competes with the model.</b> On a board with 4 or 8 GB shared with a model, 128 MiB per sign-in matters if many sign in at once. Argon2id at 19 MiB took {HM[AR]:.1f} ms here; limit concurrent sign-ins either way.</li>
   <li><b>No framework needed.</b> The standard library server has nothing to install or patch, which suits an air-gapped board; a framework adds convenience and a dependency list to keep signed (Lesson 76).</li>
  </ul>
'''))

S.append(dict(id="security", toc="Security corner", h2="Security corner: the usual web mistakes", body='''
  <ul>
   <li><b>Filter before ranking, never in the prompt.</b> A model told not to reveal something can be talked into it (OWASP LLM02 sensitive information disclosure); a search that never returns the chunk cannot leak it.</li>
   <li><b>Keep the key out of the code.</b> The token key is created at start or read from a protected file, never written in the source or the logs; changing it signs everyone out, which is the way to revoke all sessions.</li>
   <li><b>Escape everything from documents.</b> Show answers as text. Log the user, the question and the citations (Lesson 80), not passwords or tokens.</li>
  </ul>
'''))

S.append(dict(id="meaning", toc="Real world", h2="Where this is used", body='''
  <ul>
   <li><b>Company assistants</b> answer only from documents the asking employee may already open.</li>
   <li><b>Field terminals</b> on a closed network serve manuals to technicians with a sign-in and a role.</li>
   <li><b>Any public API</b> returns 401, 403, 413 and 429 for the same reasons as here.</li>
  </ul>
  <p>The pattern to remember: prove who is asking on every request, decide what they may see before searching, and limit how much they can ask.</p>
'''))

ROUTE = [("Who is asking", "Sections 1–3 · the service, passwords, session tokens", ["why", "passwords", "tokens"]),
         ("What they may do", "Sections 4–6 · roles and clearance, limits and tests, a real server", ["roles", "limits", "serve"]),
         ("Try and secure it", "Sections 7–10, the quiz, then the notebook", ["lab", "edge", "security", "meaning", "quiz", "code"])]

QUIZ = {
 "q1": [
  ["Why is a plain SHA-256 of a password not enough?", ["A stolen file can be guessed at millions a second", "Because SHA-256 can be turned back into the password with a little algebra", "Because SHA-256 outputs are far too long to store for every user", "Because SHA-256 only works on numbers and never on text"], 0, "About 2.2 million guesses a second on one core here.",
   [None, "It cannot be reversed; it can be guessed fast.", "32 bytes.", "It hashes bytes."]],
  ["What stops a user changing their token to say another name?", ["The name inside the token is kept in a secret code nobody can read", "The signature no longer matches", "The token expires after fifteen minutes anyway, so it cannot matter", "The page hides the token from the user at all times"], 1, "Only the server has the key, and the forged token was refused.",
   ["The body is only base64, readable by anyone.", None, "Expiry does not stop forging.", "It can be read anyway."]],
 ],
 "q2": [
  ["Where must the clearance filter go?", ["In the prompt, telling the model not to mention restricted text", "In the search, before any answer is written", "In the page, hiding restricted sentences from the reader", "In the log, marking which answers were restricted ones"], 1, "A search that never returns a chunk cannot leak it.",
   ["A prompt is not a lock.", None, "The text already reached the browser.", "Too late."]],
  ["What does status 429 tell a client?", ["It must sign in again before it can ask anything else", "It has no right to open this page at all, whoever it is", "Too many requests: slow down", "The server has crashed and someone needs to restart it"], 2, "Bucket of 5, 2 a second: 5 × 200 then 15 × 429.",
   ["That is 401.", "That is 403.", None, "That would be a 500."]],
 ],
 "final": [
  ["Which password function does OWASP recommend first?", ["SHA-256 with a random salt for each user", "Argon2id, 19 MiB, 2 passes, 1 lane", "MD5 run many thousands of times in a row", "PBKDF2 with 1,000 rounds"], 1, "Then scrypt N = 2^17, r = 8, p = 1; PBKDF2 600,000 only where FIPS is required.",
   ["Far too fast.", None, "Broken and fast.", "Far too few rounds."]],
  ["About how long would trying all 1.6 × 10^13 passphrases take at 2.6 scrypt guesses a second?", ["A few hours on one ordinary core", "About three months of guessing", "About 195,000 years", "About 195 years of guessing"], 2, "1.6 × 10^13 ÷ 2.6 ≈ 6.2 × 10^12 s; on average half that.",
   ["Far more.", "That is SHA-256’s speed.", None, "A thousand times more."]],
  ["Why do unknown users get the same scrypt work at sign-in?", ["So sign-in time does not reveal which names exist", "Because the database needs a stored hash for every possible name", "So that the server stays warm and fast for the requests that follow", "Because scrypt cannot be skipped once it starts"], 0, "Timing would otherwise tell an attacker which user names are real.",
   [None, "It does not.", "Not the reason.", "It can be skipped; we choose not to."]],
  ["Why send the token in a header rather than a cookie?", ["Headers are encrypted on the way and cookies never are", "Cookies expire far too quickly to hold a whole session", "Headers are much shorter than cookies and so faster", "Another site cannot make the browser add it"], 3, "No cross-site request forgery; keep it in memory, never in a link.",
   ["Both travel the same way; HTTPS encrypts both.", "Not the reason.", "Not the reason.", None]],
  ["With no clearance filter, how often did a reader see restricted text?", ["Never, because the model refused to show it", "42 citations", "Only once, in one answer", "21 times, once for each question"], 1, "Both filters brought it to 0.",
   ["There is no model refusing here.", None, "Far more.", "21 is the number of restricted questions."]],
  ["What subtle leak remains with one shared index?", ["The word-rarity table was built from every lesson", "The token key is stored inside the index itself", "The page shows restricted text in a faint grey", "Nothing at all remains once the filter is on"], 0, "A strict system keeps one index per clearance level.",
   [None, "The key is separate.", "Nothing is shown.", "One remains."]],
  ["Why show answers with textContent?", ["It is faster to draw on the screen", "A script inside a passage is shown, never run", "It keeps the page layout and colours neat and tidy", "It compresses the answer text before showing it"], 1, "Documents can be written by anyone.",
   ["Speed is not the point.", None, "Layout is not the point.", "No compression."]],
  ["Eight clients at once got p50 13.57 ms against 2.34 ms for one. Why?", ["The network between the clients and the server was slow", "Python runs one thread’s code at a time", "The model was loaded eight separate times into memory", "The token checks failed and had to be tried again"], 1, "They queued; 316 answers a second in total.",
   ["It was all on one machine.", None, "There is no model.", "All returned 200."]],
 ],
}

STEPSJS = r'''
const TK=[['Sign in','POST /login amna + password → scrypt check, 396 ms','ok'],['Token','body = {u: amna, exp: now + 900}; sig = HMAC(key, body)','ok'],
 ['Ask','Authorization: Bearer body.sig → recompute HMAC, compare: match, not expired → 200','ok'],
 ['Forge','change body to {u: sara} and keep the old sig','bad'],['Check','HMAC(key, new body) ≠ old sig → 401 sign in first','chk'],
 ['Expire','after 15 minutes exp < now → 401; sign in again','chk']];
function drawT(st){let h='';TK.slice(0,Math.max(0,st)).forEach((r,i)=>{const c=r[2]==='ok'?'var(--ok)':r[2]==='bad'?'var(--hot)':'var(--acc)';const y=12+i*47;
 h+=`<rect x="14" y="${y}" width="392" height="40" rx="8" style="fill:color-mix(in srgb,${c} 18%,transparent);stroke:${c}"/><text x="26" y="${y+25}" style="font:12.5px var(--f-body);fill:var(--ink)">${r[0]}: ${r[1].slice(0,56)}</text>`});return h}
AM.stepper('tksteps',{steps:TK.map(x=>[x[0],x[1],'']),draw:drawT});
'''

LABJS = r'''
const $=id=>document.getElementById(id);
const ROLE={reader:{cl:0,audit:false},analyst:{cl:1,audit:false},admin:{cl:1,audit:true}};
const B={};function take(u,now){const b=B[u]||(B[u]={left:5,t:now});b.left=Math.min(5,b.left+(now-b.t)/1000*2);b.t=now;if(b.left>=1){b.left-=1;return true}return false}
function send(){const u=$('au').value,t=$('at').value,p=$('ap').value,now=performance.now();
 if(p==='big')return[413,'request too large (checked before anything else, so a huge body costs nothing)'];
 if(t!=='good')return[401,t==='none'?'sign in first':t==='expired'?'sign in first (token expired)':'sign in first (signature does not match)'];
 if(!take(u,now))return[429,'too many requests, slow down'];
 if(p==='audit')return ROLE[u].audit?[200,'audit entries shown']:[403,'not allowed'];
 return[200,'answer from Lessons 1 to '+(ROLE[u].cl?'50':'30')+' only']}
function show(rs){$('ares').innerHTML=rs.map(r=>`<div><span>${r[1]}</span><b class="num">${r[0]}</b></div>`).join('')}
$('ago').onclick=()=>show([send()]);
$('aburst').onclick=()=>{const rs=[];for(let i=0;i<20;i++)rs.push(send());const c={};rs.forEach(r=>c[r[0]]=(c[r[0]]||0)+1);show(Object.entries(c).map(([k,v])=>[k,v+' of 20 requests']))};
show([[ '–','choose and press Send']]);
'''

LESSON = dict(
    num=85, slug="85-backend-ui-auth", stage=13, stage_name="Build agentRAG end to end", concept="backend",
    title="Backend, API, UI and authentication", short="Backend, API, UI and auth",
    lede="Serve the system to several people on one machine or a closed network: an API, a page, sign-in, roles, clearance and limits, with the standard library only. You will measure what password hashing costs, test every status code, see where a clearance filter must go, and time a real server.",
    minutes=50, needs="needs Lesson 78",
    sections=S, route=ROUTE, quiz=QUIZ, js=[STEPSJS, LABJS],
    notebook="lesson-85-backend-ui-auth.ipynb",
    nb_note="Everything but the last cell runs in the browser version, with smaller password settings there; the real server cell needs Colab or your own computer.",
    nb_intro="Now build the service: hash passwords, sign session tokens, filter by clearance, test every status code, and serve it for real.",
    keyterms=[("web-api", "API"), ("password-hashing", "password hashing"), ("session-token", "session token"), ("http-status", "status codes")],
    prev=("Lesson 84 · Evaluating the whole system", "A scorecard and checked judges.", "../84-rag-evaluation/"),
    next=("Lesson 86 · Observability without a cloud", "See inside every request with traces you keep on the machine.", "../86-observability/"),
    next_text="The service answers, but when an answer is slow or wrong you cannot see why. Lesson 86 adds traces, with the standard OpenTelemetry names for agent steps, kept on the machine.",
    read=f'Chip Huyen, <i>Designing Machine Learning Systems</i> (O’Reilly, 2022), chapter 7 (model deployment and serving) and chapter 10 (infrastructure); then the <a href="{OWASP}">OWASP Password Storage Cheat Sheet</a>.',
)

CHEAT = dict(
    lede="Passwords, session tokens, roles and clearance, limits and status codes, with what each measured. Prints on one sheet.",
    key_aria="passwords are stored with a slow salted hash; each request carries an HMAC-signed token; the clearance filter runs inside search; a token bucket limits each user",
    key=[(None, "401 who? 403 not allowed", "Codes", "413 too big, 429 slow down"), ("Token", "body . HMAC(key, body)", "Filter", "inside search")],
    boxes=[
     dict(wide=True, h="The big idea", body='<p>A service behind an <a href="../../../glossary/#web-api">API</a>: <a href="../../../glossary/#password-hashing">slow salted password hashes</a>, a signed <a href="../../../glossary/#session-token">session token</a> on every request, roles for actions, clearance applied in search, and <a href="../../../glossary/#http-status">status codes</a> that tell the client what to do.</p>'),
     dict(h="One hash, this machine", body=f'<table><tr><td>SHA-256</td><td class="eq">{R["sha256_us"]} µs</td></tr><tr><td>PBKDF2 600k</td><td class="eq">{HM[PB]:.0f} ms</td></tr><tr><td>scrypt 2^17</td><td class="eq">{HM[SC]:.0f} ms</td></tr><tr><td>Argon2id 19 MiB</td><td class="eq">{HM[AR]:.1f} ms</td></tr></table>'),
     dict(h="Measured", body=f'<table><tr><td>leaks, no filter</td><td class="eq">42</td></tr><tr><td>leaks, filtered</td><td class="eq">0</td></tr><tr><td>ask p50 / p95</td><td class="eq">{LT["ask_1_client"]["p50"]} / {LT["ask_1_client"]["p95"]} ms</td></tr><tr><td>tests passed</td><td class="eq">12 of 12</td></tr></table>'),
     dict(h="Watch out", body='<ul><li>A prompt is not a lock.</li><li>Keep the key out of code and logs.</li><li>Escape text from documents.</li><li>Same work for unknown users.</li></ul>'),
     dict(wide=True, h="In code", body='<pre><code>sig = b64(hmac.new(KEY, body.encode(), hashlib.sha256).digest())\nif not hmac.compare_digest(sig, given): return 401\nidx, sc = search(q, 5, allow=lambda c: level(c["doc"]) &lt;= user_level)\nif not bucket.take(now): return 429</code></pre>'),
    ])

NB_TOP = "This notebook is the coding half. Run each cell from top to bottom (Shift+Enter). Everything but the last cell runs in the browser lab, where passwords use a smaller setting so the lab stays quick."
APP = open(os.path.join(HERE, "l85_app_ref.py"), encoding="utf-8").read()
REF = open(os.path.join(HERE, "l85_ref.py"), encoding="utf-8").read()
def part(a, b): return REF.split(a, 1)[1].split(b, 1)[0].strip("\n")
C3 = "import statistics as st, time, json, hashlib, secrets\nR = {}\n" + part("# ---------- password hashing: what one guess costs\n", "# ---------- tokens").replace(
    'ph = {\n      "PBKDF2', 'ph = {} if LAB else {\n      "PBKDF2').replace('try:\n    import argon2', 'if LAB: ph["the browser lab\'s stand-in (never on a server)"] = timeit(lambda: kdf("hunter2", salt), 3)\ntry:\n    import argon2') + '''
print("SHA-256:", R["sha256_us"], "microseconds a hash" + ("  (browser lab: slower than a server)" if LAB else ""))
for k, v in R["hash_ms"].items(): print(f"{k:<45} {v:>8.1f} ms")'''
C4 = part("# ---------- tokens\n", "# ---------- clearance") + "\nprint(R[\"tokens\"])"
C5 = part("# ---------- clearance: where the filter goes\n", "# ---------- status codes") + '''
for m, c in R["clearance"].items(): print(f"{m:<14} restricted citations {c['leaked_citations']:>3}; restricted questions: {c['restricted'][1]} answered with their words, {c['restricted'][2]} refused; open: {c['open'][1]} of {c['open'][0]}")'''
C6 = part("# ---------- status codes: every case the service must get right\n", "# ---------- a real server") + '''
for t in R["tests"]: print(("ok  " if t["ok"] else "FAIL"), t["case"], "->", t["got"])'''
C7 = '''import sys
if sys.platform == "emscripten":
    print("The browser lab cannot open network sockets: run this cell on Colab or your own computer.")
else:
    import threading, urllib.request, urllib.error
''' + "\n".join("    " + l for l in part("# ---------- a real server on this machine\n", "json.dump(R").splitlines()) + '''
    print(R["latency"])'''
NOTEBOOK = [
 ("md", "## 1. The course corpus and the Stage 13 kit"),
 ("code", K.KIT),
 ("md", "## 2. The service: passwords, tokens, roles, limits and `handle`\n\nOne function takes a request as plain values and returns a status code and a reply, so every rule can be tested without a network."),
 ("code", APP),
 ("md", "## 3. What one password guess costs"),
 ("code", C3),
 ("md", "## 4. Session tokens: good, expired, forged"),
 ("code", C4),
 ("md", "## 5. Clearance: where the filter goes"),
 ("code", C5),
 ("md", "## 6. Every status code, tested"),
 ("code", C6),
 ("md", "## 7. A real server on this machine\n\nThis cell opens a server on 127.0.0.1 and sends it 700 questions. It needs Colab or your own computer."),
 ("code", C7),
 ("md", "## Try changing this\n\n- Make the bucket 10 a second with bursts of 20. How many of 20 instant asks pass now?\n- Give the analyst role the audit action. Which test fails, and is that the test or the rule being wrong?\n- Add a route `POST /logout` that cannot really revoke a signed token. What would you need to store to make logout real?"),
]
NOTEBOOK = add_your_turns(NOTEBOOK, os.path.join(HERE, "l85_yt.py"))

F = "../lessons/85-backend-ui-auth/"
TERMS = [
 dict(id="web-api", name="API (web service)", also="HTTP API, endpoint, backend", defn="A program that takes requests over a network, such as POST /ask with a question, and returns answers in a fixed format, usually JSON, with a status code.",
      phys="Our standard-library service answered at 2.34 ms p50 with one client and 316 questions a second with eight, before any model time.", first=(F + "#why", "Lesson 85 · 1 From a script to a service"), rel=["http-status", "session-token"]),
 dict(id="password-hashing", name="Password hashing", also="key derivation function, Argon2id, scrypt", defn="Storing a slow, salted, often memory-hard hash of a password instead of the password, so each guess against a stolen file is expensive.",
      phys="One SHA-256 took 0.45 µs here; scrypt at OWASP’s setting took 391 ms, about 2.6 guesses a second on one core.", first=(F + "#passwords", "Lesson 85 · 2 Storing passwords"), rel=["session-token", "hmac"]),
 dict(id="session-token", name="Session token", also="bearer token, signed token", defn="A short record of who signed in and until when, signed by the server, sent with every request so the password is checked only once.",
      phys="A token whose name was changed to another user failed the HMAC check and got 401.", first=(F + "#tokens", "Lesson 85 · 3 Sessions"), rel=["password-hashing", "hmac", "rbac"]),
 dict(id="http-status", name="HTTP status codes", also="401, 403, 413, 429", defn="Three-digit codes that say how a request ended: 200 done, 400 bad request, 401 not signed in, 403 not allowed, 404 no such page, 413 too large, 429 too many requests.",
      phys="Twenty asks in one second from one user: 5 got 200 and 15 got 429.", first=(F + "#limits", "Lesson 85 · 5 Limits, status codes and tests"), rel=["token-bucket", "web-api"]),
]
