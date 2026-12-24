/* Offline support for the course site (modernise plan D4).
   - Every course page you open is saved in the "am-pages" store; tapping
     "Save this stage for offline" on the home page saves a whole stage.
   - Pages are fetched fresh when online and the saved copy is used offline.
   - Styles, scripts and fonts are kept in a store named for this version;
     a new version deletes the old store and fetches the saved pages again.
   - The notebook lab (lab/) and notebook files are left alone: they are much
     larger and keep their own storage. */
const VER = '18';
const SHELL = 'am-shell-' + VER, PAGES = 'am-pages';
const BASE = new URL(self.registration.scope).pathname;          // e.g. /ai-mastery/
const SKIP = /^(lab\/|jupyterlite\/|notebooks\/|tools\/|sw\.js)/;
const CORE = ['', 'offline.html', 'glossary/', 'concept-map/', 'sources/',
  'assets/site.css?v=' + VER, 'assets/lesson.css?v=' + VER, 'assets/site.js?v=' + VER, 'assets/lesson.js?v=' + VER,
  'assets/review.json', 'assets/course.json', 'assets/search.json', 'assets/icon.svg', 'assets/icon-192.png',
  'assets/fonts/geist.woff2', 'assets/fonts/geist-mono.woff2', 'assets/fonts/inter-latin.woff2',
  'assets/fonts/inter-greek.woff2', 'assets/fonts/literata-greek.woff2'];

self.addEventListener('install', e => e.waitUntil((async () => {
  const shell = await caches.open(SHELL), pages = await caches.open(PAGES);
  await Promise.all(CORE.map(async p => {
    const url = BASE + p, isPage = p === '' || p.endsWith('/') || p.endsWith('.html');
    try { const r = await fetch(url, {cache: 'no-cache'}); if (r.ok) await (isPage ? pages : shell).put(url, r); } catch (_) {}
  }));
  await self.skipWaiting();
})()));

self.addEventListener('activate', e => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k !== SHELL && k !== PAGES) await caches.delete(k);
  await self.clients.claim();
  // a new version is out: fetch every saved page again so offline copies match it
  const pages = await caches.open(PAGES);
  for (const req of await pages.keys()) {
    try { const r = await fetch(req, {cache: 'no-cache'}); if (r.ok) await pages.put(req, r); } catch (_) {}
  }
})()));

const key = u => { const x = new URL(u); x.search = ''; x.hash = ''; if (x.pathname.endsWith('/index.html')) x.pathname = x.pathname.slice(0, -10); return x.href; };

self.addEventListener('fetch', e => {
  const req = e.request, u = new URL(req.url);
  if (req.method !== 'GET' || u.origin !== location.origin || !u.pathname.startsWith(BASE)) return;
  if (SKIP.test(u.pathname.slice(BASE.length))) return;
  if (req.mode === 'navigate') {
    e.respondWith((async () => {
      const pages = await caches.open(PAGES);
      try {
        const r = await fetch(req);
        if (r.ok && r.type === 'basic') e.waitUntil(pages.put(key(req.url), r.clone()));
        return r;
      } catch (_) {
        return (await pages.match(key(req.url))) || (await caches.match(BASE + 'offline.html')) || Response.error();
      }
    })());
    return;
  }
  // styles, scripts, fonts, pictures, data: versioned files from the store first,
  // the rest from the network first so they stay current
  const versioned = u.search.includes('v=') || u.pathname.includes('/fonts/') || /\.(png|svg|woff2)$/.test(u.pathname);
  e.respondWith((async () => {
    const shell = await caches.open(SHELL);
    if (versioned) {
      const hit = await caches.match(req); if (hit) return hit;
      const r = await fetch(req); if (r.ok) e.waitUntil(shell.put(req, r.clone())); return r;
    }
    try { const r = await fetch(req); if (r.ok) e.waitUntil(shell.put(req, r.clone())); return r; }
    catch (err) { const hit = await caches.match(req, {ignoreSearch: true}); if (hit) return hit; throw err; }
  })());
});
