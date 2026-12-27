{
const root0 = document.body;
const T = {
  es: { mark: 'Marcar como leído', done: 'Leído ✓', read: 'leídos', of: 'de', terms: 'términos', copy: 'Copiar', copied: 'Copiado', fail: 'No se pudo', title: root0.dataset.tEs, menu: 'Abrir índice', other: 'EN' },
  en: { mark: 'Mark as read', done: 'Read ✓', read: 'read', of: 'of', terms: 'terms', copy: 'Copy', copied: 'Copied', fail: "Couldn't copy", title: root0.dataset.tEn, menu: 'Open contents', other: 'ES' }
};
const root = document.documentElement;
const shade = document.getElementById('shade'), mb = document.getElementById('mb');
const cur = document.getElementById('cur'), pg = document.getElementById('pg'), bar = document.getElementById('bar');
const langBtn = document.getElementById('lang');
const K = 'libro-llm-leidos', KL = 'libro-llm-idioma';
const baseId = id => id.replace(/^en-/, '');
let leidos = [];
try { leidos = JSON.parse(localStorage.getItem(K) || '[]'); } catch (e) { leidos = []; }
if (!Array.isArray(leidos)) leidos = [];
const allIds = new Set([...document.querySelectorAll('.l-es section.cap')].map(s => s.id));
const deAqui = () => leidos.filter(id => allIds.has(id)).length;
// enlaces antiguos: si el capítulo vive en otra página, ir allí
const DONDE = window.LIBRO_DONDE || {};
if (location.hash.length > 1) {
  const h = location.hash.slice(1), b = baseId(h);
  if (!document.getElementById(h) && DONDE[b]) location.replace(DONDE[b] + '#' + h);
}

let lang = 'es';
if (location.hash.startsWith('#en-')) lang = 'en';
else if (location.hash.length > 1 && document.getElementById(location.hash.slice(1))) lang = 'es';
else {
  let saved = null;
  try { saved = localStorage.getItem(KL); } catch (e) {}
  if (saved === 'es' || saved === 'en') lang = saved;
  else if ((navigator.language || '').toLowerCase().startsWith('en')) lang = 'en';
}
const nav = () => document.getElementById('nav-' + lang);
const abrir = on => {
  document.querySelectorAll('.nav').forEach(n => n.classList.toggle('on', on && n === nav()));
  shade.classList.toggle('on', on); mb.setAttribute('aria-expanded', on);
};
mb.addEventListener('click', () => abrir(!nav().classList.contains('on')));
shade.addEventListener('click', () => abrir(false));
document.querySelectorAll('.nav a').forEach(a => a.addEventListener('click', () => abrir(false)));
document.addEventListener('keydown', e => { if (e.key === 'Escape') abrir(false); });

const pintar = () => {
  const t = T[lang];
  document.querySelectorAll('.nav a[data-c]').forEach(a => a.classList.toggle('done', leidos.includes(a.dataset.c)));
  document.querySelectorAll('.lei').forEach(b => {
    const d = leidos.includes(b.dataset.c);
    const bl = b.closest('.l-en') ? 'en' : 'es';
    b.classList.toggle('done', d);
    b.textContent = d ? T[bl].done : T[bl].mark;
  });
  pg.textContent = deAqui() + ' / ' + allIds.size + ' ' + t.read;
};
document.querySelectorAll('.lei').forEach(b => b.addEventListener('click', () => {
  const c = b.dataset.c;
  leidos = leidos.includes(c) ? leidos.filter(x => x !== c) : [...leidos, c];
  try { localStorage.setItem(K, JSON.stringify(leidos)); } catch (e) {}
  pintar();
}));

let actual = 'portada';
const ponerIdioma = (l, saltar) => {
  lang = l; root.lang = l;
  const t = T[l];
  document.title = t.title; cur.textContent = t.title;
  langBtn.textContent = t.other; mb.setAttribute('aria-label', t.menu);
  try { localStorage.setItem(KL, l); } catch (e) {}
  pintar(); filtrarTodo();
  if (saltar) {
    const id = (l === 'en' ? 'en-' : '') + actual;
    const el = document.getElementById(id);
    if (el) { el.scrollIntoView(); history.replaceState(null, '', '#' + id); }
  }
};
langBtn.addEventListener('click', () => ponerIdioma(lang === 'es' ? 'en' : 'es', true));

const obs = new IntersectionObserver(es => {
  es.forEach(e => {
    if (!e.isIntersecting) return;
    actual = baseId(e.target.id);
    cur.textContent = e.target.dataset.t || T[lang].title;
    document.querySelectorAll('.nav a').forEach(a => a.classList.toggle('act', a.hash === '#' + e.target.id));
  });
}, { rootMargin: '-70px 0px -70% 0px' });
document.querySelectorAll('.portada, section.cap').forEach(s => obs.observe(s));

const onScroll = () => {
  const h = document.documentElement;
  bar.style.width = (100 * h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight)) + '%';
};
addEventListener('scroll', onScroll, { passive: true });

document.querySelectorAll('pre').forEach(p => {
  const b = document.createElement('button');
  const bl = () => p.closest('.l-en') ? 'en' : 'es';
  b.className = 'cp'; b.type = 'button'; b.textContent = T[bl()].copy;
  b.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(p.querySelector('code').innerText); b.textContent = T[bl()].copied; }
    catch (e) { b.textContent = T[bl()].fail; }
    setTimeout(() => b.textContent = T[bl()].copy, 1500);
  });
  p.appendChild(b);
});

const norm = s => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '');
const filtros = [['gq', 'gn', 'glos', 'es'], ['gq-en', 'gn-en', 'glos-en', 'en']].map(([q, n, d, l]) => {
  const inp = document.getElementById(q), out = document.getElementById(n), dl = document.getElementById(d);
  if (!inp || !dl) return () => {};
  const dts = [...dl.querySelectorAll('dt')];
  const f = () => {
    const v = norm(inp.value.trim()); let c = 0;
    dts.forEach(dt => {
      const dd = dt.nextElementSibling;
      const ok = !v || norm(dt.textContent + ' ' + dd.textContent).includes(v);
      dt.hidden = dd.hidden = !ok; if (ok) c++;
    });
    if (out) out.textContent = c + ' ' + T[l].of + ' ' + dts.length + ' ' + T[l].terms;
  };
  inp.addEventListener('input', f);
  return f;
});
const filtrarTodo = () => filtros.forEach(f => f());

addEventListener('hashchange', () => {
  const l = location.hash.startsWith('#en-') ? 'en' : (location.hash.length > 1 ? 'es' : lang);
  if (l !== lang) ponerIdioma(l, false);
});
ponerIdioma(lang, false);
if (location.hash.length > 1) { const el = document.getElementById(location.hash.slice(1)); if (el) el.scrollIntoView(); }
onScroll();
}
