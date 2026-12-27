/* CBB Model — static site. Data comes from data/*.json written nightly by BuildSite.py. */
'use strict';

// v3 is the official model (its bets are the "official picks"); Formula and v2 are benchmarks that
// still make their own bets, analysed on the Models tab.
const MODELS = [
  { key: 'v3', label: 'v3', color: '#a78bfa', note: 'Box-score ratings + v2 blend' },
  { key: 'v2', label: 'v2', color: '#22c55e', note: 'XGBoost: KenPom, rest, form' },
  { key: 'formula', label: 'Formula', color: '#3b9eff', note: 'KenPom efficiency × tempo' },
];
const OFFICIAL = 'v3';
const WIN_PAYOUT = 100 / 110;   // a 1u bet at -110 wins 0.91u
const S = { meta: null, teams: {}, games: [], ui: {}, off: {} };
const $app = document.getElementById('app');

/* ---------------- helpers ---------------- */
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(d);
const sgn = (v, d = 1) => (v === null || v === undefined) ? '—' : (v > 0 ? '+' : '') + Number(v).toFixed(d);
const fmtLine = x => x === null || x === undefined ? '—' : x === 0 ? 'PK' : (x > 0 ? '+' : '') + x;
const team = id => S.teams[String(id)];
const initials = n => (n || '?').split(/\s+/).slice(0, 2).map(w => w[0]).join('').toUpperCase();

function logo(side, cls = 'logo') {
  if (!side || !side.id) return `<span class="logo-fallback">${esc(initials(side && side.name))}</span>`;
  const src = side.logo || `https://a.espncdn.com/i/teamlogos/ncaa/500/${side.id}.png`;
  return `<img class="${cls}" loading="lazy" src="${src}" alt="" onerror="this.outerHTML='<span class=&quot;logo-fallback&quot;>${esc(initials(side.name))}</span>'">`;
}
function shortName(side) {
  if (!side) return '?';
  if (side.short) return side.short;
  const t = team(side.id);
  if (t) return t.name.split(' ').length > 1 ? schoolOf(t.name) : t.name;
  return side.name;
}
// ESPN display names are "School Mascot"; drop the mascot using the KenPom school name length as a guide
function schoolOf(name) {
  const w = name.split(' ');
  if (w.length <= 2) return w[0];
  const twoWordMascots = ['Blue Devils', 'Tar Heels', 'Horned Frogs', 'Red Storm', 'Golden Eagles', 'Fighting Irish', 'Crimson Tide',
    'Yellow Jackets', 'Demon Deacons', 'Golden Gophers', 'Nittany Lions', 'Scarlet Knights', 'Sun Devils', 'Rainbow Warriors',
    'Fighting Illini', 'Red Raiders', 'Blue Hens', 'Mean Green', 'Golden Hurricane', 'Black Knights', 'Thundering Herd',
    'Ragin\' Cajuns', 'Red Foxes', 'Purple Aces', 'River Hawks', 'Mountain Hawks', 'Blue Raiders', 'Golden Bears', 'Golden Flashes',
    'Running Rebels', 'Fighting Hawks', 'Golden Griffins', 'Big Green', 'Blue Demons', 'Red Wolves', 'Great Danes', 'Green Wave',
    'Golden Lions', 'Golden Panthers', 'Wolf Pack', 'Runnin\' Bulldogs', 'Black Bears', 'Golden Grizzlies', 'Sea Wolves', 'Lady Bears',
    'Delta Devils', 'Mountain Hawks', 'Red Flash', 'Purple Eagles', 'Golden Rams', 'Bearkats', 'Fighting Camels', 'Blue Hose'];
  for (const m of twoWordMascots) if (name.endsWith(' ' + m)) return name.slice(0, -m.length - 1);
  return w.slice(0, -1).join(' ');
}
function etTime(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  return d.toLocaleTimeString('en-US', { timeZone: 'America/New_York', hour: 'numeric', minute: '2-digit' }) + ' ET';
}
function niceDate(ymd, opts = { weekday: 'short', month: 'short', day: 'numeric' }) {
  const [y, m, d] = ymd.split('-').map(Number);
  return new Date(Date.UTC(y, m - 1, d, 12)).toLocaleDateString('en-US', { ...opts, timeZone: 'UTC' });
}

const hasModel = g => MODELS.some(m => g[m.key]);

/* ---------------- bets ----------------
   A model's bet is stored per game (BuildSite: g[model].bet = {side, label, edge, prob, units, retro}).
   Records count ONLY bets. A bet's result is the stored ATS grade (it grades the model's side, which is
   always the bet side); a push or a game graded only on the site falls back to the final score. */
// Two markets, tracked separately everywhere: against the spread and over/under.
// g[model].bet / .ats = spread bet and grade; g[model].ou_bet / .ou = O/U bet and grade.
const MARKETS = {
  ats: { bet: 'bet', grade: 'ats', label: 'ATS' },
  ou: { bet: 'ou_bet', grade: 'ou', label: 'O/U' },
};
const betOf = (g, key, mk = 'ats') => (g[key] && g[key][MARKETS[mk].bet]) || null;
function betResult(g, key, mk = 'ats') {
  const b = betOf(g, key, mk);
  if (!b || !g.final) return null;
  const stored = g[key][MARKETS[mk].grade];
  if (stored === 1) return 'W';
  if (stored === 0) return 'L';
  if (mk === 'ou') {
    if (g.total_line === null || g.total_line === undefined) return null;
    const tot = g.final.home + g.final.away;
    if (tot === g.total_line) return 'P';
    return (tot > g.total_line) === (b.side === 'over') ? 'W' : 'L';
  }
  if (g.spread === null || g.spread === undefined) return null;
  const c = (g.final.home - g.final.away) + g.spread;
  if (c === 0) return 'P';
  return (c > 0) === (b.side === 'home') ? 'W' : 'L';
}
const betUnits = (b, r) => r === 'W' ? (b.units || 1) * WIN_PAYOUT : r === 'L' ? -(b.units || 1) : 0;

function betStats(key, games, mk = 'ats') {
  const st = { bets: 0, w: 0, l: 0, p: 0, pending: 0, units: 0, risked: 0, probSum: 0, retro: 0, live: 0, daily: {} };
  for (const g of games) {
    const b = betOf(g, key, mk);
    if (!b) continue;
    st.bets++; st.probSum += b.prob || 0; b.retro ? st.retro++ : st.live++;
    const r = betResult(g, key, mk);
    if (!r) { st.pending++; continue; }
    if (r === 'W') st.w++; else if (r === 'L') st.l++; else st.p++;
    const u = betUnits(b, r);
    st.units += u; st.risked += r === 'P' ? 0 : (b.units || 1);
    st.daily[g.date] = (st.daily[g.date] || 0) + u;
  }
  st.n = st.w + st.l;
  st.pct = st.n ? st.w / st.n * 100 : null;
  st.avgProb = st.bets ? st.probSum / st.bets * 100 : null;
  st.roi = st.risked ? st.units / st.risked * 100 : null;
  return st;
}
const recStr = s => `${s.w}-${s.l}${s.p ? '-' + s.p : ''}`;
const resChip = r => r ? `<span class="res ${r}">${r === 'P' ? 'PUSH' : r}</span>` : '<span class="res pend">PENDING</span>';
const retroTag = b => b && b.retro ? '<span class="tag retro" title="Bet applied after the fact to the stored pre-game prediction and line">RETRO</span>' : '';
const unitsStr = u => `${u > 0 ? '+' : ''}${u.toFixed(2)}u`;
const cardId = g => `card-${g.date}-${g.home.id || T_(g.home.name)}-${g.away.id || T_(g.away.name)}`;
const T_ = s => String(s || '').replace(/[^A-Za-z0-9]/g, '');
// Per-viewer UI memory (e.g. whether Today's plays is open); storage can be blocked, so never required
const lsGet = k => { try { return localStorage.getItem(k); } catch (e) { return null; } };
const lsSet = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* ignore */ } };
/* ATS | O/U toggle; `ui` holds the page's chosen market in ui.mk */
const marketToggle = (ui, attr = 'data-mk') => `<div class="seg">${Object.entries(MARKETS).map(([k, m]) =>
  `<button class="chip ${(ui.mk || 'ats') === k ? 'on' : ''}" ${attr}="${k}">${m.label}</button>`).join('')}</div>`;

/* ---------------- data ---------------- */
async function load() {
  const get = p => fetch(`data/${p}.json`, { cache: 'no-store' }).then(r => { if (!r.ok) throw new Error(p); return r.json(); });
  const [meta, teams, games] = await Promise.all([get('meta'), get('teams'), get('games')]);
  S.meta = meta; S.teams = teams; S.games = games.filter(hasModel);
  S.nhl = await get('nhl').catch(() => null);   // NHL page data (NHLSite.py); the CBB site works without it
  await checkOffDays();
  const t = new Date(meta.generated_at);
  document.getElementById('updated').textContent =
    'Data updated ' + t.toLocaleString('en-US', { timeZone: 'America/New_York', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }) + ' ET';
}

/* Days off (Dec 25 2026): if the data has nothing for today, ask ESPN's schedule. No games = the pages say so instead of
   showing the last slate. Games not posted yet: last night's slate stays up until the model runs; an older one is not shown.
   If ESPN can't be reached nothing changes. S.off[sport] = message; S.liveDay = the CBB day live scores still grade. */
async function checkOffDays() {
  const day = new Date(Date.now() - 6 * 3600e3).toLocaleDateString('en-CA', { timeZone: 'America/New_York' });   // a day runs 6 AM to 6 AM ET
  const last = xs => xs.reduce((m, g) => g.date > m ? g.date : m, '');
  const check = async (sp, path, latest) => {
    if (latest >= day) return;
    try {
      const r = await fetch(`https://site.api.espn.com/apis/site/v2/sports/${path}dates=${day.replace(/-/g, '')}`, { cache: 'no-store', signal: AbortSignal.timeout(5000) });
      const ev = r.ok && (await r.json()).events; if (!Array.isArray(ev)) return;
      const n = ev.filter(e => !/POSTPONED|CANCELED/.test(((e.status || {}).type || {}).name || '')).length;
      if (!n) S.off[sp] = 'No games today'; else if (latest < dayBefore(day)) S.off[sp] = "Today's games aren't posted yet";
    } catch (e) { /* keep the last slate */ }
  };
  await Promise.all([check('cbb', 'basketball/mens-college-basketball/scoreboard?groups=50&limit=400&', last(S.games)),
    S.nhl && check('nhl', 'hockey/nhl/scoreboard?', last(S.nhl.games))]);
  S.day = day; S.liveDay = S.meta.today;
  if (S.off.cbb) S.meta.today = day;
}

/* ---------------- live record (today only) ----------------
   Grades today's official picks from ESPN's live scoreboard as games finish. Picks and lines stay exactly as
   the morning run saved them; only scores are read. A full-game pick counts once ESPN marks the game final,
   a 1H pick once the half is over. Games are matched by ESPN team ids (as stored, then flipped, like
   BuildSite). Nothing is saved: the next morning run still writes the official results. */
const LIVE_EVERY_MS = 3 * 60 * 1000;
const LIVE = { finals: {}, halves: {}, at: null, err: false, timer: null };
async function fetchLive() {
  try {
    const r = await fetch('https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard'
      + `?dates=${S.liveDay.replace(/-/g, '')}&groups=50&limit=400`, { cache: 'no-store' });
    if (!r.ok) throw new Error(r.status);
    const finals = {}, halves = {};
    for (const ev of (await r.json()).events || []) {
      const c = (ev.competitions || [])[0], st = (ev.status || {}).type || {};
      if (!c) continue;
      const side = {};
      for (const x of c.competitors || []) side[x.homeAway] = x;
      if (!side.home || !side.away) continue;
      const key = `${side.home.team.id}-${side.away.team.id}`;
      const done = st.state === 'post' && st.completed === true;
      if (done) finals[key] = { home: Number(side.home.score), away: Number(side.away.score) };
      const h1 = s => ((s.linescores || []).find(p => p.period === 1) || {}).value;
      const halfOver = done || st.name === 'STATUS_HALFTIME' || ((ev.status || {}).period || 0) >= 2;
      if (halfOver && has(h1(side.home)) && has(h1(side.away))) halves[key] = { home: Number(h1(side.home)), away: Number(h1(side.away)) };
    }
    Object.assign(LIVE, { finals, halves, at: new Date(), err: false });
  } catch (e) { LIVE.err = true; }
}
// Today's game with live scores filled in (stored scores always win)
function liveGame(g) {
  if (g.date !== S.liveDay) return g;
  const same = `${g.home.id}-${g.away.id}`, flip = `${g.away.id}-${g.home.id}`;
  const pick = m => m[same] ? m[same] : m[flip] ? { home: m[flip].away, away: m[flip].home } : null;
  return { ...g, final: g.final || pick(LIVE.finals), h1_final: g.h1_final || pick(LIVE.halves) };
}
// W-L-P / pending / units for today's official picks: kind 'picks' = ATS + O/U, 'h1' = 1H O/U
function todayTally(kind) {
  const mks = kind === 'h1' ? ['h1'] : ['ats', 'ou'], out = {};
  for (const m of mks) out[m] = { w: 0, l: 0, p: 0, pend: 0, units: 0 };
  for (const g of S.games.filter(x => x.date === S.meta.today).map(liveGame)) {
    for (const m of mks) {
      let r, u = 1;
      if (m === 'h1') { const p = h1Pick(g); if (!p) continue; r = p.result; }
      else { const b = betOf(g, OFFICIAL, m); if (!b) continue; r = betResult(g, OFFICIAL, m); u = b.units || 1; }
      const s = out[m];
      if (!r) { s.pend++; continue; }
      r === 'W' ? s.w++ : r === 'L' ? s.l++ : s.p++;
      s.units += r === 'W' ? u * WIN_PAYOUT : r === 'L' ? -u : 0;
    }
  }
  return out;
}
// Graded official picks from the 7 days before today (today has its own live card): kind 'ats', 'ou', 'picks' = ATS + O/U, 'h1' = 1H O/U
function last7Card(kind) {
  const t = new Date(S.meta.today + 'T12:00:00Z'), days = new Set();
  for (let i = 1; i <= 7; i++) { const d = new Date(t); d.setUTCDate(t.getUTCDate() - i); days.add(d.toISOString().slice(0, 10)); }
  const gs = S.games.filter(g => days.has(g.date));
  const T = {};
  if (kind === 'h1') {
    const s = T.h1 = { w: 0, l: 0, p: 0, units: 0 };
    for (const g of gs) { const r = (h1Pick(g) || {}).result; if (!r) continue;
      r === 'W' ? s.w++ : r === 'L' ? s.l++ : s.p++; s.units += r === 'W' ? WIN_PAYOUT : r === 'L' ? -1 : 0; }
  } else for (const mk of (kind === 'picks' ? ['ats', 'ou'] : [kind])) T[mk] = betStats(OFFICIAL, gs, mk);
  const all = Object.values(T), sum = f => all.reduce((a, s) => a + s[f], 0);
  const tot = { w: sum('w'), l: sum('l'), p: sum('p') }, u = sum('units'), n = tot.w + tot.l;
  const split = kind === 'picks' ? `ATS ${recStr(T.ats)} · O/U ${recStr(T.ou)} · ` : '';
  const label = kind === 'ats' || kind === 'ou' ? `${MARKETS[kind].label} last 7 days` : 'Last 7 days';
  return `<div class="stat"><div class="k">${label}</div>
      <div class="v num">${n + tot.p ? recStr(tot) : '—'}</div>
      <div class="d">${n ? `${split}${fmt(tot.w / n * 100, 0)}% · <span class="${u >= 0 ? 'pos' : 'neg'}">${unitsStr(u)}</span>` : 'no graded picks'}</div></div>`;
}
function liveCard(kind) {
  const T = todayTally(kind), all = Object.values(T), sum = f => all.reduce((a, s) => a + s[f], 0);
  const tot = { w: sum('w'), l: sum('l'), p: sum('p') }, pend = sum('pend'), u = sum('units');
  const n = tot.w + tot.l + tot.p + pend;
  const split = kind === 'h1' ? '' : `ATS ${recStr(T.ats)} · O/U ${recStr(T.ou)} · `;
  const when = LIVE.err ? 'live scores unavailable' : LIVE.at
    ? 'live · ' + LIVE.at.toLocaleTimeString('en-US', { timeZone: 'America/New_York', hour: 'numeric', minute: '2-digit' }) + ' ET'
    : 'loading live scores…';
  return `<div class="stat live" id="live-${kind}"><div class="k">Today so far · ${niceDate(S.meta.today)}</div>
      <div class="v num">${n ? recStr(tot) : '—'}</div>
      <div class="d">${!n ? (kind === 'h1' ? 'no 1H O/U picks today' : 'no official picks today')
        : `${split}${tot.w + tot.l ? `<span class="${u >= 0 ? 'pos' : 'neg'}">${unitsStr(u)}</span> · ` : ''}${pend ? pend + ' pending' : 'all graded'}`}</div>
      <div class="d live-at">${n ? when : ''}</div></div>`;
}
// Compact record bar for Games ('picks') and 1H ('h1'): today (live) + last 7 days, link to Results
function recBar(kind) {
  const mks = kind === 'h1' ? [['h1', '1H O/U']] : [['ats', 'ATS'], ['ou', 'O/U']];
  const T = todayTally(kind), l7 = daysBack(7), wk = S.games.filter(g => l7.has(g.date));
  const rec = (s, pend) => s.w + s.l + s.p
    ? `<b class="num">${recStr(s)}</b><span class="u num ${s.units >= 0 ? 'pos' : 'neg'}">${unitsStr(s.units)}</span>${pend ? ` <span class="mut small">+${pend} pending</span>` : ''}`
    : pend ? `<span class="mut">${pend} pending</span>` : '<span class="mut">—</span>';
  const when = LIVE.err ? 'live scores unavailable' : LIVE.at
    ? 'live ' + LIVE.at.toLocaleTimeString('en-US', { timeZone: 'America/New_York', hour: 'numeric', minute: '2-digit' }) + ' ET' : '';
  const goMk = kind === 'h1' ? 'h1' : 'ats';
  return `<div class="recbar" id="live-${kind}"><table class="sc-table"><thead><tr><th></th><th>Today${when ? ` <span class="live-at">${when}</span>` : ''}</th><th>Last 7 days</th></tr></thead><tbody>
      ${mks.map(([mk, lab]) => `<tr><th>${lab}</th><td>${rec(T[mk], T[mk].pend)}</td><td>${rec(mkStats(mk, wk), 0)}</td></tr>`).join('')}</tbody></table>
    <a class="recbar-go" href="#/cbb/results" onclick="S.ui.results=Object.assign(S.ui.results||{per:'season'},{mk:'${goMk}',date:null})">Full results →</a></div>`;
}
// W / L / PUSH chip on a game card's official pick box (live for today; blank until graded)
const pickChip = (g, mk) => { const r = mk === 'h1' ? (h1Pick(liveGame(g)) || {}).result : betResult(liveGame(g), OFFICIAL, mk);
  return `<span class="pick-res" data-live="${cardId(g)}|${mk}">${r ? resChip(r) : ''}</span>`; };
/* Final-score bar on top of each game card (Dec 11 2026, user): the final next to our projection. CBB from stored
   results or ESPN live finals; NHL from the live grading scoreboard (NLIVE). */
function finalBar(awayName, homeName, f, tag = 'Final', proj = null, dp = 1) {
  if (!f || !has(f.home) || !has(f.away)) return '';
  const side = (nm, sc, won, cls) => `<div class="fsb-t ${cls}${won ? ' w' : ''}"><span class="fsb-n">${esc(nm)}</span><b class="num">${sc}</b></div>`;
  const pj = `<span class="fsb-p num">total ${f.away + f.home}</span>`;   // projections sit right below on the card
  return `<div class="fsb">${side(awayName, f.away, f.away > f.home, 'a')}<div class="fsb-m"><span class="fsb-k">${esc(tag)}</span>${pj}</div>${side(homeName, f.home, f.home > f.away, 'h')}</div>`;
}
// CBB card bar: full game (Games page) or first half (1H page), with our projection under the label
function cbbFinalBar(g, half = false) {
  const x = liveGame(g), v3 = x[OFFICIAL] || {};
  return half ? finalBar(shortName(x.away), shortName(x.home), x.h1_final, '1st half', { away: v3.h1_away, home: v3.h1_home })
              : finalBar(shortName(x.away), shortName(x.home), x.final, 'Final', { away: v3.away, home: v3.home });
}
const cbbUnfinished = () => S.games.some(g => g.date === S.liveDay && !liveGame(g).final);
async function refreshLive() {
  await fetchLive();
  for (const kind of ['picks', 'h1']) { const el = document.getElementById('live-' + kind); if (el) el.outerHTML = recBar(kind); }
  const today = new Map(S.games.filter(g => g.date === S.liveDay).map(g => [cardId(g), g]));
  document.querySelectorAll('[data-live]').forEach(el => {
    const [id, mk] = el.dataset.live.split('|'), g = today.get(id);
    if (g) el.outerHTML = pickChip(g, mk);
  });
  if (document.getElementById('psec') && S.ui.picksAt) injectPicks(...S.ui.picksAt);   // Picks rows show live W / L too
  document.querySelectorAll('[data-fs]').forEach(el => { const [id, half] = el.dataset.fs.split('|'), g = today.get(id); if (g) el.innerHTML = cbbFinalBar(g, half === 'h1'); });
  const left = Object.values({ ...todayTally('picks'), ...todayTally('h1') }).some(s => s.pend) || cbbUnfinished();
  if (!left && !LIVE.err && LIVE.timer) { clearInterval(LIVE.timer); LIVE.timer = null; }   // everything graded
}
function startLive() {
  const any = Object.values({ ...todayTally('picks'), ...todayTally('h1') }).some(s => s.pend) || cbbUnfinished();
  if (!any) return;                                   // nothing left to grade or score today
  refreshLive();
  LIVE.timer = setInterval(() => { if (!document.hidden) refreshLive(); }, LIVE_EVERY_MS);
  document.addEventListener('visibilitychange', () => { if (!document.hidden && LIVE.timer) refreshLive(); });
}

/* ---------------- router ---------------- */
const routes = { picks: renderPicks, h1: renderH1, results: renderResults, models: renderResults, scorecard: renderResults,
                 ratings: renderRatings, team: renderTeam };
function route() {
  // #/ = home; #/cbb/<page>/<arg> = college basketball; #/nhl, #/nfl = other sports.
  // Old links without a sport (#/picks, #/team/123) still open the CBB page.
  const parts = (location.hash || '#/').replace(/^#\/?/, '').split('/').filter(Boolean);
  let sport = parts[0] || 'home';
  if (routes[sport]) { parts.unshift('cbb'); sport = 'cbb'; }
  document.querySelectorAll('#sports a').forEach(a => a.classList.toggle('active', a.dataset.sport === sport));
  const SUB = { cbb: [['picks', 'Games', '#/cbb/picks'], ['h1', '1H', '#/cbb/h1'], ['results', 'Results', '#/cbb/results'], ['ratings', 'Team Ratings', '#/cbb/ratings']],
                nhl: [['games', 'Games', '#/nhl'], ['props', 'Props', '#/nhl/props'], ['power', 'Power', '#/nhl/power'], ['results', 'Results', '#/nhl/results']] };
  const tabsEl = document.getElementById('tabs'), upd = document.getElementById('updated');
  tabsEl.innerHTML = (SUB[sport] || []).map(([k, l, h]) => `<a href="${h}" data-route="${k}">${l}</a>`).join('');
  tabsEl.appendChild(upd);
  tabsEl.hidden = !SUB[sport];
  document.getElementById('footer').hidden = sport !== 'cbb';
  // Brand by page: Home = Bet Penguin, CBB = Hoop Penguin, NHL = Puck Penguin (hockey penguin logo)
  const nhl = sport === 'nhl', home = !['cbb', 'nhl', 'nfl'].includes(sport), brand = document.querySelector('.brand');
  const name = nhl ? ['Puck', 'Penguin'] : home ? ['Bet', 'Penguin'] : ['Hoop', 'Penguin'];
  if (brand) {
    brand.querySelector('img').src = nhl ? 'nhl-penguin.png' : 'hoop-penguin.png';
    brand.querySelector('span').innerHTML = `${name[0]}<b> ${name[1]}</b>`;
  }
  document.title = name.join(' ');
  if (sport === 'cbb') {
    const name = parts[1] || 'picks', arg = parts[2];
    const tab = name === 'team' ? 'ratings' : (name === 'scorecard' || name === 'models') ? 'results' : name;
    document.querySelectorAll('#tabs a').forEach(a => a.classList.toggle('active', a.dataset.route === tab));
    (routes[name] || renderPicks)(arg);
  } else if (sport === 'nhl') {
    const v = ['results', 'power', 'props'].includes(parts[1]) ? parts[1] : 'games';
    document.querySelectorAll('#tabs a').forEach(a => a.classList.toggle('active', a.dataset.route === v));
    ({ results: renderNHLResults, power: renderNHLPower, props: renderNHLProps }[v] || renderNHL)();
  } else if (sport === 'nfl') renderSoon(sport);
  else renderHome();
  injectPicks(sport, parts[1] || (sport === 'cbb' ? 'picks' : 'games'));
  const tgt = S.ui.scrollTo && document.getElementById(S.ui.scrollTo);
  S.ui.scrollTo = null;
  if (tgt) { tgt.scrollIntoView({ block: 'start' }); tgt.classList.remove('flash'); void tgt.offsetWidth; tgt.classList.add('flash'); }
  else window.scrollTo(0, 0);
}


/* ================= shared CBB record helpers (Home card + Results) ================= */
const h1Stats = gs => { const s = { w: 0, l: 0, p: 0, units: 0, daily: {} };
  for (const g of gs) { const p = h1Pick(g), r = p && p.result; if (!r) continue;
    r === 'W' ? s.w++ : r === 'L' ? s.l++ : s.p++;
    const u = r === 'W' ? WIN_PAYOUT : r === 'L' ? -1 : 0; s.units += u; s.daily[g.date] = (s.daily[g.date] || 0) + u; }
  s.n = s.w + s.l; s.pct = s.n ? s.w / s.n * 100 : null; return s; };
const mkStats = (mk, gs) => mk === 'h1' ? h1Stats(gs) : betStats(OFFICIAL, gs, mk);
const daysBack = n => { const t0 = new Date(S.meta.today + 'T12:00:00Z'), out = new Set();
  for (let i = 1; i <= n; i++) { const d = new Date(t0); d.setUTCDate(t0.getUTCDate() - i); out.add(d.toISOString().slice(0, 10)); }
  return out; };
const RMK = [['ats', 'ATS'], ['ou', 'O/U'], ['h1', '1H']];
function cbbRecordTable(only) {      // only = one market key (Results page tab); none = all rows (Home)
  const yd = dayBefore(S.meta.today), l7 = daysBack(7);
  const periods = [S.games.filter(g => g.date === yd), S.games.filter(g => l7.has(g.date)), S.games];
  const cell = s => s.w + s.l + s.p
    ? `<b class="num">${recStr(s)}</b><span class="u num ${s.units >= 0 ? 'pos' : 'neg'}">${unitsStr(s.units)}</span>` : '<span class="mut">—</span>';
  return `<table class="sc-table"><thead><tr><th></th><th>Yesterday</th><th>Last 7</th><th>Season</th></tr></thead><tbody>
      ${RMK.filter(([mk]) => !only || mk === only).map(([mk, lab]) => `<tr><th>${lab}</th>${periods.map(gs => `<td>${cell(mkStats(mk, gs))}</td>`).join('')}</tr>`).join('')}
    </tbody></table>`;
}

/* ================= HOME (all sports) ================= */
const SPORTS = {
  cbb: { name: 'College Basketball', icon: '🏀', status: 'live' },
  nhl: { name: 'NHL', icon: '🏒', status: 'Beta', note: 'Our own expected-goals model with team, lineup and goalie ratings. Predictions only, no official picks yet.' },
  nfl: { name: 'NFL', icon: '🏈', status: 'Coming later', note: 'Planned after the NHL model.' },
};
// Status dot on each sport tab: green = picks today, grey = nothing live yet
function setSportDots() {
  const today = S.games.filter(g => g.date === S.meta.today);
  const live = { cbb: today.some(g => betOf(g, OFFICIAL) || betOf(g, OFFICIAL, 'ou') || h1Pick(g)), nhl: nhlToday().length > 0, nfl: false };
  document.querySelectorAll('#sports a[data-sport]').forEach(a => {
    const k = a.dataset.sport; if (!(k in live)) return;
    a.classList.toggle('has-picks', live[k]);
    a.title = live[k] ? 'Picks today' : (SPORTS[k] && SPORTS[k].status) || '';
  });
}
function renderHomeOld() {   // replaced by the redesign's renderHome below
  const today = S.games.filter(g => g.date === S.meta.today);
  const nAts = today.filter(g => betOf(g, OFFICIAL)).length, nOu = today.filter(g => betOf(g, OFFICIAL, 'ou')).length;
  const nH1 = today.filter(g => h1Pick(g)).length;
  const season = betStats(OFFICIAL, S.games), seasonOu = betStats(OFFICIAL, S.games, 'ou');
  const recTable = cbbRecordTable();
  const soon = k => { const s = SPORTS[k]; return `<a class="sport-card soon" href="#/${k}">
      <div class="sc-head"><span class="sc-icon">${s.icon}</span><span class="sc-name">${s.name}</span><span class="sc-status">${s.status}</span></div>
      <div class="sc-note mut">${s.note}</div></a>`; };
  $app.innerHTML = `
    <div class="page-head"><div><h1>Bet Penguin</h1>
      <div class="sub">${niceDate(S.meta.today, { weekday: 'long', month: 'long', day: 'numeric' })} · model predictions by sport</div></div></div>
    <div class="sport-grid">
      <a class="sport-card" href="#/cbb/picks">
        <div class="sc-head"><span class="sc-icon">🏀</span><span class="sc-name">College Basketball</span><span class="sc-status live">Live</span></div>
        <div class="sc-today"><b class="num">${today.length}</b> games today · <b class="num">${nAts + nOu}</b> official picks
          <span class="mut">(${nAts} ATS · ${nOu} O/U)</span> · <b class="num">${nH1}</b> 1H picks</div>
        ${recTable}
        <div class="sc-go">Open CBB →</div>
      </a>
      ${nhlHomeCard()}${soon('nfl')}
    </div>`;
}
function renderSoon(k) {
  const s = SPORTS[k];
  $app.innerHTML = `<div class="page-head"><div><h1>${s.icon} ${s.name}</h1><div class="sub">${s.status}</div></div></div>
    <div class="empty">${s.note}<br><a class="link-inline" href="#/">← Home</a></div>`;
}
/* ================= NHL (beta) =================
   Data: data/nhl.json from NHLSite.py (Databricks nhl_predictions, written by NHLPredict.py). The NHL run happens
   later in the day and can be re-run as goalies are confirmed; each run replaces games that haven't started.
   No official picks yet: "Value" = expected return per 1u at the Vegas price if our odds are right. */
const nhlDates = () => S.nhl ? [...new Set(S.nhl.games.map(g => g.date))].sort().reverse() : [];
const nhlSlate = () => nhlDates()[0];                       // last slate the model ran (live scores grade this one)
const nhlDay = () => S.off.nhl ? S.day : nhlSlate();        // day the pages show
const nhlOn = d => d ? S.nhl.games.filter(g => g.date === d) : [];
const nhlToday = () => nhlOn(nhlDay());
const odds = x => has(x) ? (x > 0 ? '+' : '') + Math.round(x) : '—';
const evCell = (ev, best) => has(ev) ? `<span class="num ${ev > 0 ? 'pos' : 'mut'}${best ? ' ev-best' : ''}">${ev > 0 ? '+' : ''}${(ev * 100).toFixed(1)}%</span>` : '<span>—</span>';
const nhlTime = iso => iso ? new Date(iso).toLocaleTimeString('en-US', { timeZone: 'America/New_York', hour: 'numeric', minute: '2-digit' }) + ' ET' : '';
const nhlRec = s => s && (s.w + s.l + s.p) ? `<b class="num">${s.w}-${s.l}${s.p ? '-' + s.p : ''}</b> <span class="num ${s.units >= 0 ? 'pos' : 'neg'}">${s.units >= 0 ? '+' : ''}${s.units.toFixed(2)}u</span>` : '<span class="mut">no graded picks yet</span>';
const NHL_MKT = { ml: 'Moneyline', total: 'Total', pl: 'Puck line', reg: 'Regulation' };
const fairOdds = p => has(p) && p > 0 && p < 1 ? (p >= 0.5 ? -100 * p / (1 - p) : 100 * (1 - p) / p) : null;
// regulation prices for the whole slate are pulled at the first hourly run (:05) within 4 hours of the day's first puck drop
const regPullTime = g => { const first = S.nhl.games.filter(x => x.date === g.date && x.time).map(x => x.time).sort()[0] || g.time;
  const t = new Date(new Date(first).getTime() - 4 * 3600e3); if (t.getMinutes() > 5) t.setHours(t.getHours() + 1); t.setMinutes(5, 0, 0); return t.toISOString(); };
function nhlPicks(g) {
  if (g.picks && g.picks.length) return g.picks.map(p => `<div class="official-banner beta-pick">
      <div class="ob-top"><span class="ob-label">BETA PICK · ${(NHL_MKT[p.market] || p.market).toUpperCase()}</span>${p.result ? `<span class="res ${p.result}">${p.result}${p.result !== 'P' ? ' ' + sgn(p.units_won, 2) + 'u' : ''}</span>` : ''}</div>
      <div class="ob-pick">${esc(p.label)}${has(p.good_til) ? ` <span class="tag good-til">Good til ${p.good_til > 0 ? '+' : ''}${p.good_til}</span>` : ''}</div>
      <div class="ob-meta num">value ${sgn(p.ev * 100, 1)}% · ${fmt(p.prob * 100, 0)}% to win · ${fmt(p.units, 0)}U · locked ${esc(nhlTime(p.locked_utc || g.locked))}</div>${p.goalie_note ? `<div class="ob-meta">⚠ ${esc(p.goalie_note)}</div>` : ''}</div>`).join('');
  if (g.no_pick) return `<div class="nhl-locked mut">Locked ${esc(nhlTime(g.locked))} · ${esc(g.no_pick)}</div>`;
  return '';
}
// Bets on watch: the best side of each market with 3%+ value that hasn't locked as a beta pick yet
const NHL_EV_MIN = 0.03, NHL_EV_MIN_PL = 0.06, NHL_EV_MIN_ML = 0.01, NHL_EV_MIN_TOT = 0.01, NHL_ML_MAX_FAV = -170;   // ML: 1%+ on the market blend (v4.6); totals 1%+ (Dec 17 2026)
// Moneyline picks use a 50/50 blend of our win chance and the market's no-vig chance (NHLPredict BLEND_W, Dec 10 2026)
const blendHome = g => has(g.p_blend_home) ? g.p_blend_home : has(g.mkt_home) ? (g.p_home + g.mkt_home) / 2 : g.p_home;
const evAt = (p, m) => has(p) && has(m) ? p * (m > 0 ? m / 100 : 100 / -m) - (1 - p) : null;
const goodTil = prob => { const w = (NHL_EV_MIN_ML + 1 - prob) / prob; return w >= 1 ? Math.ceil(100 * w) : -Math.floor(100 / w); };
function nhlWatch(g) {
  const locked = new Set((g.picks || []).map(p => p.market)), a = g.away, h = g.home, out = [];
  const best = opts => opts.filter(o => has(o.ev) && has(o.price)).sort((x, y) => y.ev - x.ev)[0];
  const bh = blendHome(g);
  const ml = best([{ label: `${a.abbr} ML`, price: a.ml, ev: evAt(1 - bh, a.ml), prob: 1 - bh }, { label: `${h.abbr} ML`, price: h.ml, ev: evAt(bh, h.ml), prob: bh }]
    .filter(o => has(o.price) && o.price >= NHL_ML_MAX_FAV));
  if (!locked.has('ml') && ml && ml.ev >= NHL_EV_MIN_ML) out.push({ ...ml, til: goodTil(ml.prob) });
  if (has(g.total)) {
    const tot = best([{ label: `Over ${fmt(g.total)}`, price: g.over_odds ?? -110, ev: g.ev_over }, { label: `Under ${fmt(g.total)}`, price: g.under_odds ?? -110, ev: g.ev_under }]);
    if (!locked.has('total') && tot && tot.ev >= NHL_EV_MIN_TOT) out.push(tot);
  }
  const pl = g.pl || {}, rg = g.reg || {};
  if (has(pl.pl_home)) {
    const b = best([{ label: `${a.abbr} ${sgn(-pl.pl_home, 1)}`, price: pl.pl_odds_away, ev: pl.ev_pl_away },
                    { label: `${h.abbr} ${sgn(pl.pl_home, 1)}`, price: pl.pl_odds_home, ev: pl.ev_pl_home }]);
    if (!locked.has('pl') && b && b.ev >= NHL_EV_MIN_PL) out.push(b);
  }
  // regulation: favorite only (the moneyline favorite = lower price)
  const fav = has(a.ml) && has(h.ml) && a.ml !== h.ml ? (h.ml < a.ml ? 'home' : 'away') : null;
  if (!locked.has('reg') && fav) {
    const f = fav === 'home' ? { abbr: h.abbr, price: rg.reg_home, ev: rg.ev_reg_home } : { abbr: a.abbr, price: rg.reg_away, ev: rg.ev_reg_away };
    if (has(f.price)) { if (has(f.ev) && f.ev >= NHL_EV_MIN) out.push({ label: `${f.abbr} Reg ML`, price: f.price, ev: f.ev }); }
    else if (rg.reg_watch === fav) out.push({ label: `${f.abbr} Reg ML`, price: null, ev: null, est: true, note: `regulation line at ${nhlTime(regPullTime(g))}` });
  }
  return out;
}
function nhlWatchBox(g, w) {
  if (!w.length) return '';
  const conf = [g.away, g.home].every(s => s.goalie && s.goalie.status === 'Confirmed');
  const why = conf ? 'locks next run if it holds' : 'waiting on goalies';
  return `<div class="gc-watch"><div class="h">Watching</div>${w.map(x => `<div><b>${esc(x.label)}${x.est ? '' : ' ' + odds(x.price)}</b>
    ${x.est ? '' : `<span class="num pos">${sgn(x.ev * 100, 1)}%</span>`}${has(x.til) ? ` <span class="mut">· good til ${odds(x.til)}</span>` : ''}
    <span class="mut">· ${x.est ? esc(x.note) + ' (model likes this favorite on the moneyline)' : why}</span></div>`).join('')}</div>`;
}
// Game card (redesign 2026-12-10): logos + big projected score on team-colour fades, win bar with our odds vs the market,
// value chips for bets over the thresholds, O/U + 60-minute lines, goalie boxes, full price table in a dropdown.
// Team colours: ESPN primary colour, or its alternate when the primary is too dark for the dark card.
const NHL_COLORS = {'ANA': '#fc4c02', 'BOS': '#fdb71a', 'BUF': '#00468b', 'CAR': '#e30426', 'CBJ': '#e31937', 'CGY': '#dd1a32', 'CHI': '#e31937', 'COL': '#005ea3', 'DAL': '#20864c', 'DET': '#e30526', 'EDM': '#ff4c00', 'FLA': '#e51937', 'LAK': '#a2aaad', 'MIN': '#124734', 'MTL': '#c41230', 'NJD': '#e30b2b', 'NSH': '#fdba31', 'NYI': '#00529b', 'NYR': '#0056ae', 'OTT': '#dd1a32', 'PHI': '#fe5823', 'PIT': '#fdb71a', 'SEA': '#a3dce4', 'SJS': '#00788a', 'STL': '#0070b9', 'TBL': '#003e7e', 'TOR': '#003e7e', 'UTA': '#7ab2e1', 'VAN': '#003e7e', 'VGK': '#344043', 'WPG': '#c41230', 'WSH': '#d71830'};
const noVig = (a, b) => { const i = m => m < 0 ? -m / (-m + 100) : 100 / (m + 100); const x = i(a), y = i(b); return x / (x + y); };
const NICK2 = ['Maple Leafs', 'Blue Jackets', 'Red Wings', 'Golden Knights'];
const nick = n => { n = String(n || ''); const m = NICK2.find(x => n.endsWith(' ' + x)); return m || n.split(' ').pop(); };
function n2Team(s) {
  return `<div class="n2-team"><img class="logo" src="${esc(s.logo)}" alt="">
    <b>${esc(s.abbr)}</b><span>${esc(nick(s.name))}</span>${s.b2b ? '<span class="tag b2b">B2B</span>' : ''}</div>`;
}
function n2Goalie(s) {
  const g = s.goalie || {};
  if (!g.name) return `<div class="n2-g"><span class="mut">${esc(s.abbr)} starter not listed</span><span class="mut small">league-average goalie used</span></div>`;
  const conf = g.status === 'Confirmed', r = g.rating * 100;
  return `<div class="n2-g"><span class="n2-gn">${esc(g.name)}</span>
    <span><span class="n2-pill ${conf ? 'ok' : 'exp'}">${esc(conf ? 'Confirmed' : g.status || 'Unknown')}</span>
    <span class="num ${r > 2 ? 'pos' : r < -2 ? 'neg' : 'mut'}">${sgn(r, 0)}% vs avg</span></span></div>`;
}
function n2Chips(g) {
  const a = g.away, h = g.home, pl = g.pl || {}, rg = g.reg || {}, out = [];
  const add = (label, price, ev, min) => { if (has(ev) && has(price) && ev >= min) out.push({ label: `${label} ${odds(price)}`, ev }); };
  const bh = blendHome(g);
  if (has(a.ml) && a.ml >= NHL_ML_MAX_FAV) add(`${a.abbr} ML`, a.ml, evAt(1 - bh, a.ml), NHL_EV_MIN_ML);
  if (has(h.ml) && h.ml >= NHL_ML_MAX_FAV) add(`${h.abbr} ML`, h.ml, evAt(bh, h.ml), NHL_EV_MIN_ML);
  if (has(g.total)) { add(`Over ${fmt(g.total)}`, g.over_odds ?? -110, g.ev_over, NHL_EV_MIN_TOT); add(`Under ${fmt(g.total)}`, g.under_odds ?? -110, g.ev_under, NHL_EV_MIN_TOT); }
  if (has(pl.pl_home)) { add(`${a.abbr} ${sgn(-pl.pl_home, 1)}`, pl.pl_odds_away, pl.ev_pl_away, NHL_EV_MIN_PL); add(`${h.abbr} ${sgn(pl.pl_home, 1)}`, pl.pl_odds_home, pl.ev_pl_home, NHL_EV_MIN_PL); }
  const fav = has(a.ml) && has(h.ml) && a.ml !== h.ml ? (h.ml < a.ml ? 'home' : 'away') : null;
  if (fav === 'home') add(`${h.abbr} Reg`, rg.reg_home, rg.ev_reg_home, NHL_EV_MIN);
  if (fav === 'away') add(`${a.abbr} Reg`, rg.reg_away, rg.ev_reg_away, NHL_EV_MIN);
  out.sort((x, y) => y.ev - x.ev);
  return out.length ? `<div class="n2-chips">${out.map(c => `<span class="n2-chip"><b>${esc(c.label)}</b> <span class="num pos">${sgn(c.ev * 100, 1)}%</span></span>`).join('')}</div>`
    : `<div class="n2-chips"><span class="n2-chip none">No value at these prices</span></div>`;
}
function n2Table(g) {
  const a = g.away, h = g.home, pl = g.pl || {}, rg = g.reg || {};
  const bh = blendHome(g);
  const rows = [[`${esc(a.abbr)} ML <span class="mut small">blend ${odds(fairOdds(1 - bh))}</span>`, odds(a.ml), odds(a.model_ml), evCell(evAt(1 - bh, a.ml))],
                [`${esc(h.abbr)} ML <span class="mut small">blend ${odds(fairOdds(bh))}</span>`, odds(h.ml), odds(h.model_ml), evCell(evAt(bh, h.ml))]];
  if (has(g.total)) {
    rows.push([`Over ${fmt(g.total)}`, odds(g.over_odds ?? -110), odds(fairOdds(g.p_over)), evCell(g.ev_over)]);
    rows.push([`Under ${fmt(g.total)}`, odds(g.under_odds ?? -110), odds(fairOdds(1 - g.p_over)), evCell(g.ev_under)]);
  }
  if (has(pl.pl_home)) {
    rows.push([`${esc(a.abbr)} ${sgn(-pl.pl_home, 1)}`, odds(pl.pl_odds_away), odds(fairOdds(1 - pl.p_pl_home)), evCell(pl.ev_pl_away)]);
    rows.push([`${esc(h.abbr)} ${sgn(pl.pl_home, 1)}`, odds(pl.pl_odds_home), odds(fairOdds(pl.p_pl_home)), evCell(pl.ev_pl_home)]);
  }
  if (has(rg.p_reg_home)) {
    const pend = `<span class="mut small">${esc(nhlTime(regPullTime(g)))}</span>`;
    rows.push([`${esc(a.abbr)} Reg`, has(rg.reg_away) ? odds(rg.reg_away) : pend, odds(fairOdds(rg.p_reg_away)), has(rg.reg_away) ? evCell(rg.ev_reg_away) : '<span>—</span>']);
    rows.push([`${esc(h.abbr)} Reg`, has(rg.reg_home) ? odds(rg.reg_home) : pend, odds(fairOdds(rg.p_reg_home)), has(rg.reg_home) ? evCell(rg.ev_reg_home) : '<span>—</span>']);
  }
  return `<details class="gc-more n2-all"><summary>All prices</summary><div class="gc-market">
    <div class="gc-mrow gc-mhead"><span></span><span>${esc(g.book || 'Vegas')}</span><span>Model</span><span>Value</span></div>
    ${rows.map(([l, v, m, e]) => `<div class="gc-mrow"><span>${l}</span><span class="num">${v}</span><span class="num gc-model">${m}</span>${e}</div>`).join('')}</div></details>`;
}
// Game card v3 (Dec 18 2026, user): every pick shows our price vs the market (+ the halfway blend explained for puck line /
// regulation); the win bar marks the market with the gap hatched. Team colours: NHL_COLORS above.
function nhlCard(g) {
  const a = g.away, h = g.home, rg = g.reg || {}, pl = g.pl || {}, watch = nhlWatch(g), locked = g.picks || [];
  const pc = p => Math.round(p * 100) + '%', bev = o => 100 / ((o > 0 ? o / 100 : 100 / -o) + 1);
  const ca = NHL_COLORS[a.abbr] || '#3a4a5c', ch = NHL_COLORS[h.abbr] || '#3a4a5c';
  const bh = blendHome(g), mh = has(g.mkt_home) ? g.mkt_home : has(a.ml) && has(h.ml) ? noVig(h.ml, a.ml) : null;
  const pA = 1 - g.p_home, mA = has(mh) ? 1 - mh : null, pH = g.p_home;
  const gapTeam = has(mA) ? (pA > mA ? a : h) : null, gapPts = has(mA) ? Math.abs(pA - mA) * 100 : null;
  const win = `<div class="n3-sec"><div class="n3-wl"><b>${pc(pA)}</b><span class="n3-k">Win</span><b>${pc(pH)}</b></div>
    <div class="n3-bar"><span style="flex:${pA.toFixed(3)};background:${ca}"></span><span style="flex:${pH.toFixed(3)};background:${ch}"></span>
      ${has(mA) ? `<span class="n3-hatch" style="left:${(Math.min(pA, mA) * 100).toFixed(1)}%;width:${(Math.abs(pA - mA) * 100).toFixed(1)}%"></span><span class="n3-mk" style="left:${(mA * 100).toFixed(1)}%" title="market"></span>` : ''}</div>
    ${has(gapPts) ? `<span class="n3-gap${gapPts < 1 ? ' even' : ''}">${gapPts < 1 ? 'Model &asymp; market' : `${esc(gapTeam.abbr)} +${gapPts.toFixed(1)} pts vs market`}</span>` : ''}
    <div class="n3-od"><div><span>ours <b>${odds(a.model_ml)}</b></span><span>mkt <b>${odds(a.ml)}</b></span></div><div><span>ours <b>${odds(h.model_ml)}</b></span><span>mkt <b>${odds(h.ml)}</b></span></div></div></div>`;
  const mOver = has(g.over_odds) && has(g.under_odds) ? noVig(g.over_odds, g.under_odds) : null;
  const ouGap = has(g.p_over) && has(mOver) ? (g.p_over - mOver) * 100 : null;
  const ou = has(g.total) ? `<div class="n3-box"><div><div class="n3-k">O/U ${fmt(g.total)}</div>
      <div style="margin-top:4px">proj <b>${fmt(g.exp_total)}</b> &middot; over <b>${has(g.p_over) ? pc(g.p_over) : '—'}</b> &middot; mkt ${has(mOver) ? pc(mOver) : '—'}</div></div>
      ${has(ouGap) ? `<span class="n3-chip">${Math.abs(ouGap) < .5 ? 'Even' : `${ouGap > 0 ? 'OVER' : 'UNDER'} +${Math.abs(ouGap).toFixed(1)} pts`}</span>` : ''}</div>` : '';
  const sixty = has(rg.p_reg_home) ? `<div class="n3-sec"><span class="n3-k">60 min</span><div class="n3-60"><span>${esc(a.abbr)} <b>${pc(rg.p_reg_away)}</b></span><span>OT/SO <b>${pc(rg.p_reg_draw)}</b></span><span>${esc(h.abbr)} <b>${pc(rg.p_reg_home)}</b></span></div></div>` : '';
  const gl = (s, c) => { const x = s.goalie || {};
    if (!x.name) return `<div class="n3-gl" style="--c:${c}"><b>${esc(s.abbr)} starter not listed</b><span>league-average goalie used</span></div>`;
    const ok = x.status === 'Confirmed', r = x.rating * 100;
    return `<div class="n3-gl" style="--c:${c}"><b>${esc(x.name)}</b><span class="n2-pill ${ok ? 'ok' : 'exp'}">${esc(ok ? 'Confirmed' : x.status || 'Unknown')}</span><span class="num ${r > 2 ? 'pos' : r < -2 ? 'neg' : ''}">${sgn(r, 0)}% vs avg</span></div>`; };
  const rgNv = () => { const i = m => m < 0 ? -m / (-m + 100) : 100 / (m + 100);
    if (![rg.reg_home, rg.reg_draw, rg.reg_away].every(has)) return null; const x = i(rg.reg_home), d = i(rg.reg_draw), y = i(rg.reg_away); return { home: x / (x + d + y), away: y / (x + d + y) }; };
  const parts = (mkt, side) => {
    if (mkt === 'ml') { const hs = side === 'home'; return { ours: hs ? g.p_home : 1 - g.p_home, mkt: has(mh) ? (hs ? mh : 1 - mh) : null, bet: hs ? bh : 1 - bh, blend: true }; }
    if (mkt === 'total') { const o = side === 'over', p = has(g.p_over) ? (o ? g.p_over : 1 - g.p_over) : null; return { ours: p, mkt: has(mOver) ? (o ? mOver : 1 - mOver) : null, bet: p, blend: false }; }
    if (mkt === 'pl') { const m = has(pl.pl_odds_home) && has(pl.pl_odds_away) ? noVig(pl.pl_odds_home, pl.pl_odds_away) : null, hs = side === 'home';
      const b = has(pl.p_pl_home) ? (hs ? pl.p_pl_home : 1 - pl.p_pl_home) : null, mm = has(m) ? (hs ? m : 1 - m) : null;
      return { ours: has(b) && has(mm) ? 2 * b - mm : null, mkt: mm, bet: b, blend: true }; }
    if (mkt === 'reg') { const nv = rgNv(), hs = side === 'home', o = hs ? rg.p_reg_home : rg.p_reg_away, m = nv ? (hs ? nv.home : nv.away) : null;
      return { ours: o, mkt: m, bet: has(o) && has(m) ? (o + m) / 2 : o, blend: true }; }
    return {};
  };
  const mktOf = l => /Reg ML$/.test(l) ? 'reg' : / ML$/.test(l) ? 'ml' : /^(Over|Under)/.test(l) ? 'total' : 'pl';
  const sideOf = (label, mkt) => mkt === 'total' ? (/^Over/.test(label) ? 'over' : 'under') : (label || '').startsWith(h.abbr + ' ') ? 'home' : 'away';
  const fair = p => has(p) ? odds(fairOdds(p)) : '—';
  const BAR = { ml: NHL_EV_MIN_ML, total: NHL_EV_MIN_TOT, pl: NHL_EV_MIN_PL, reg: NHL_EV_MIN };
  const goodTo = (p, bar) => { if (!has(p) || p <= 0 || p >= 1) return null; const w = (bar + 1 - p) / p; return w >= 1 ? Math.ceil(100 * w) : -Math.floor(100 / w); };
  const SHORT = new Set(['total', 'ml']);   // user, Dec 18: totals + moneyline show just our price, the market price and good-to
  const explain = (mkt, side, price, ev, prob, til0) => {
    if (SHORT.has(mkt)) {   // our price = the model's own fair odds; good-to / value use the number the pick is priced on
      const x = parts(mkt, side), p = has(prob) ? prob : x.bet, til = has(til0) ? til0 : goodTo(p, BAR[mkt]);
      return `<div class="n3-ex"><span>Our price</span><b>${fair(x.ours)}</b><i></i><span>Market price</span><b>${odds(price)}</b><i></i>
        <span class="tot">Good to</span><b class="tot">${has(til) ? odds(til) : '—'}</b><i class="tot ${ev >= 0 ? 'up' : 'dn'}">${sgn(ev * 100, 1)}% value</i></div>`;
    }
    const x = parts(mkt, side), who = mkt === 'total' ? (side === 'over' ? 'Over' : 'Under') : (side === 'home' ? h.abbr : a.abbr), need = has(price) ? bev(price) : null;
    const rows = [['Our model', x.ours], ['Market (no vig)', x.mkt]]; if (x.blend) rows.push(['Priced on: halfway', x.bet]);
    const why = has(x.ours) && has(x.mkt) ? `Our model gives <b>${esc(who)}</b> ${pc(x.ours)}; the market says ${pc(x.mkt)}. ${x.blend
      ? `We only trust half the gap, so the pick is priced on <b>${(x.bet * 100).toFixed(1)}%</b>.` : 'Totals are priced on our own number.'}${has(need) ? ` At ${odds(price)} it needs ${need.toFixed(1)}% to break even.` : ''}` : '';
    return `<div class="n3-ex">${rows.map(([k, p]) => `<span>${k}</span><b>${has(p) ? (p * 100).toFixed(1) + '%' : '—'}</b><i>${fair(p)}</i>`).join('')}
      <span class="tot">Edge at ${odds(price)}</span><b class="tot ${ev >= 0 ? 'up' : 'dn'}">${sgn(ev * 100, 1)}%</b><i class="tot">needs ${has(need) ? need.toFixed(1) + '%' : '—'}</i></div>
      ${why ? `<div class="n3-why">${why}</div>` : ''}`;
  };
  let picks = locked.map(p => { const mkt = p.market, side = p.side || sideOf(p.label, mkt), lbl = (p.label || '').replace(/\s*[+-]\d+\s*$/, '');
    return `<div class="n3-pk"><div class="n3-pkh"><span>${esc(NHL_MKT[mkt] || mkt)} &middot; locked ${esc(nhlTime(p.locked_utc || g.locked))}</span>${p.result ? `<span class="n3-res ${p.result}">${p.result}${p.result !== 'P' && has(p.units_won) ? ' ' + sgn(p.units_won, 2) + 'u' : ''}</span>` : `<span class="n3-u">${p.units || 1}u</span>`}</div>
      <div class="n3-pkl"><b>${esc(lbl)}</b><span>Locked at <b>${odds(p.price)}</b></span></div>
      ${explain(mkt, side, p.price, p.ev, p.prob, p.good_til)}
      ${SHORT.has(mkt) ? '' : `<div class="n3-ft">${has(p.good_til) ? `<span>Good to <b>${odds(p.good_til)}</b></span>` : '<span></span>'}<span>value bar ${Math.round((BAR[mkt] || NHL_EV_MIN) * 100)}%</span></div>`}
      ${p.goalie_note ? `<div class="n3-note">&#9888; ${esc(p.goalie_note)}</div>` : ''}</div>`; }).join('');
  picks += watch.map(x => { if (x.est) return `<div class="n3-why"><b>Watching ${esc(x.label)}</b> &middot; ${esc(x.note)} (model likes this favorite on the moneyline)</div>`;
    const mkt = mktOf(x.label), side = sideOf(x.label, mkt), xp = parts(mkt, side), til = has(x.til) ? x.til : goodTo(xp.bet, BAR[mkt] || NHL_EV_MIN);
    return `<div class="n3-pk w"><div class="n3-pkh"><span>${esc(NHL_MKT[mkt])} &middot; watching</span></div>
      <div class="n3-pkl"><b>${esc(x.label)}</b><span>Now <b>${odds(x.price)}</b></span></div>
      ${explain(mkt, side, x.price, x.ev, x.prob, x.til)}
      <div class="n3-ft">${has(til) && !SHORT.has(mkt) ? `<span>Good to <b>${odds(til)}</b></span>` : '<span></span>'}<span>Not a bet yet &middot; locks next run if it holds</span></div></div>`; }).join('');
  if (!picks) picks = `<div class="n3-why">${g.no_pick ? `Locked ${esc(nhlTime(g.locked))} &middot; ${esc(g.no_pick)}` : 'No value at these prices.'}</div>`;
  const lineup = [a, h].filter(s => has(s.lineup) && Math.abs(s.lineup) >= 0.4).map(s => `<b>${esc(s.abbr)}</b> lineup ${s.lineup > 0 ? 'stronger' : 'weaker'} than its recent games`).join(' &middot; ');
  const status = locked.length ? '<span class="n2-st pick">Beta pick</span>' : watch.length ? '<span class="n2-st watch">Watching</span>' : '';
  return `<div class="card nhl-card n2 ${locked.length ? 'picked' : watch.length ? 'watching' : ''}" id="nhl-${g.id}" style="--ca:${esc(ca)};--ch:${esc(ch)}">
    <div class="card-top"><span>${esc(etTime(g.time))}</span>${status}</div>
    ${(f => finalBar(a.abbr, h.abbr, f, f && !f.reg ? 'Final/OT' : 'Final', { away: a.pred, home: h.pred }))(NLIVE.finals[a.abbr + '@' + h.abbr])}
    <div class="n2-hero">${n2Team(a)}
      <div class="n2-score"><div class="mut small">Projected score</div>
        <div class="n2-big num"><span class="${pA > pH ? 'lead' : ''}">${fmt(a.pred)}</span><i>–</i><span class="${pH >= pA ? 'lead' : ''}">${fmt(h.pred)}</span></div></div>
      ${n2Team(h)}</div>
    <div class="n3b">${win}${ou}${sixty}<div class="n3-gls">${gl(a, ca)}${gl(h, ch)}</div>${picks}
      ${lineup ? `<div class="n2-lineup">${lineup}</div>` : ''}</div>
    ${n2Table(g)}</div>`;
}
function renderNHL() {
  const dates = nhlDates();
  if (!dates.length) { renderSoon('nhl'); return; }
  const ui = S.ui.nhl = S.ui.nhl || {};
  const day = nhlDay();   // today's slate only (past days live in Results)
  const gs = S.nhl.games.filter(g => g.date === day).sort((x, y) => (x.time || '').localeCompare(y.time || ''));
  const conf = gs.reduce((n, g) => n + [g.away, g.home].filter(s => s.goalie && s.goalie.status === 'Confirmed').length, 0);
  const run = S.nhl.last_run ? new Date(S.nhl.last_run).toLocaleString('en-US', { timeZone: 'America/New_York', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }) + ' ET' : '—';
  $app.innerHTML = `
    <div class="page-head"><div><h1>NHL <em>games</em> <span class="tag beta">BETA</span></h1>
      <div class="sub">${niceDate(day, { weekday: 'long', month: 'long', day: 'numeric' })}${S.off.nhl ? '' : ` · ${gs.length} games · ${conf} of ${gs.length * 2} goalies confirmed · model run ${run}`}</div></div></div>
    ${nhlViews('games')}
    ${nhlScoreboard('games')}
    ${S.off.nhl ? `<div class="empty">${S.off.nhl}.</div>` : `<div class="nhl-note mut"><b>Model</b> = our fair odds. <b>Value</b> = expected return per unit at the listed price. Plays lock with the expected goalies; if a different goalie starts, the pick stands with a note.</div>
    <div class="cards">${gs.map(nhlCard).join('')}</div>`}`;
  $app.querySelectorAll('[data-day]').forEach(b => b.onclick = () => { ui.day = b.dataset.day; renderNHL(); });
}
// Games / Results / Power / Props switch at the top of the NHL page
const nhlViews = v => '';   // redesign: Games / Props / Power / Results live in the sub tabs
// Power ratings (NHLPower.py): team strength vs a league-average team from the game model, with this-season results beside it
const NHL_EAST = new Set(['BOS', 'BUF', 'DET', 'FLA', 'MTL', 'OTT', 'TBL', 'TOR', 'CAR', 'CBJ', 'NJD', 'NYI', 'NYR', 'PHI', 'PIT', 'WSH']);
const PR_COLS = [['rating', 'Rating'], ['gd', 'Goal diff'], ['gf', 'GF'], ['ga', 'GA'], ['pts', 'Pts']];
const LUCK = 0.5;   // goals vs xG gap per game that earns a lucky / unlucky tag
function powerTable(list, ui) {
  const rows = list.filter(t => ui.conf === 'all' || (ui.conf === 'east') === NHL_EAST.has(t.abbr))
    .slice().sort((x, y) => ui.sort === 'ga' ? x.ga - y.ga : y[ui.sort] - x[ui.sort]);
  const byRating = list.slice().sort((x, y) => y.rating - x.rating), rank = new Map(byRating.map((t, i) => [t.abbr, i + 1]));
  const n = list.length, max = Math.max(...list.map(t => Math.abs(t.rating)));
  const tier = r => r <= n / 3 ? 'top' : r > 2 * n / 3 ? 'bot' : '';
  const head = PR_COLS.map(([k, l]) => `<th class="${k === 'rating' ? 'pr-r' : 'num pr-n'}${k === 'pts' ? ' pr-pts' : ''}${k === 'gf' || k === 'ga' ? ' pr-gfa' : ''}"><button class="pr-sort${ui.sort === k ? ' on' : ''}" data-sort="${k}">${l}${ui.sort === k ? ' ▾' : ''}</button></th>`).join('');
  return `<table class="pr-table"><thead><tr><th class="num">#</th><th>Team</th>${head}<th class="pr-g">Usual goalie</th></tr></thead><tbody>
    ${rows.map(t => { const r = rank.get(t.abbr), w = Math.abs(t.rating) / max * 50;
      return `<tr class="${tier(r)}" style="--tc:${esc(NHL_COLORS[t.abbr] || '#3a4a5c')}">
        <td class="num pr-rank">${r}</td>
        <td><div class="pr-team"><img class="logo" src="${esc(t.logo)}" alt=""><div><b>${esc(t.nick)}</b><span class="mut num">${t.w}-${t.l}-${t.otl} · ${t.pts} pts</span>${t.luck <= -LUCK ? '<span class="pr-luck un" title="Scoring less than its chances suggest">unlucky</span>' : t.luck >= LUCK ? '<span class="pr-luck lk" title="Scoring more than its chances suggest">lucky</span>' : ''}</div></div></td>
        <td class="pr-r"><span class="num ${t.rating >= 0 ? 'pos' : 'neg'}">${sgn(t.rating, 2)}</span>
          <span class="pr-bar"><i style="${t.rating >= 0 ? `left:50%;width:${w}%` : `right:50%;width:${w}%`}" class="${t.rating >= 0 ? 'p' : 'n'}"></i></span></td>
        <td class="num pr-n"><span class="${t.gd >= 0 ? 'pos' : 'neg'}">${sgn(t.gd, 2)}</span><span class="pr-xg mut">xG ${sgn(t.xgd, 2)}</span></td>
        <td class="num pr-n pr-gfa">${fmt(t.gf, 2)}</td><td class="num pr-n pr-gfa">${fmt(t.ga, 2)}</td><td class="num pr-n pr-pts">${t.pts}</td>
        <td class="pr-g">${esc(t.goalie || '—')} <span class="num ${t.goalie_rating > .02 ? 'pos' : t.goalie_rating < -.02 ? 'neg' : 'mut'}">${sgn(t.goalie_rating * 100, 0)}%</span></td></tr>`; }).join('')}
    </tbody></table>`;
}

function renderNHLPower() {
  const P = S.nhl && S.nhl.power;
  if (!P || !P.length) { $app.innerHTML = `<div class="page-head"><div><h1>NHL <em>power</em> <span class="tag beta">BETA</span></h1></div></div>${nhlViews('power')}<div class="empty">Power ratings are built at the first NHL run of the day.</div>`; return; }
  const list = P.map(t => ({ ...t, nick: nick(t.name), luck: has(t.gd) && has(t.xgd) ? t.gd - t.xgd : 0 }));
  const ui = S.ui.nhlPower = S.ui.nhlPower || { conf: 'all', sort: 'rating' };
  $app.innerHTML = `<div class="page-head"><div><h1>NHL <em>power</em> <span class="tag beta">BETA</span></h1>
      <div class="sub">Power ratings · through ${esc(niceDate(P[0].as_of, { month: 'short', day: 'numeric' }))}</div></div></div>
    ${nhlViews('power')}
    <p class="pr-intro mut">Expected goal difference per game vs an average team. <b>Goal diff</b> is the actual result.</p>
    <div class="controls">${[['all', 'All'], ['east', 'East'], ['west', 'West']].map(([k, l]) => `<button class="chip${ui.conf === k ? ' on' : ''}" data-conf="${k}">${l}</button>`).join('')}</div>
    <div class="pr-wrap">${powerTable(list, ui)}</div>`;
  $app.querySelectorAll('[data-conf]').forEach(b => b.onclick = () => { ui.conf = b.dataset.conf; renderNHLPower(); });
  $app.querySelectorAll('[data-sort]').forEach(b => b.onclick = () => { ui.sort = b.dataset.sort; renderNHLPower(); });
}
// Props (NHLProps.py): DraftKings player lines (from ESPN's odds feed) vs our projection, two sub tabs: shots on goal
// (S.nhl.props) and points (S.nhl.props_pts, Dec 11 2026). Beta: the side we make 60%+ likely locks (from 4h before
// the day's first puck drop) and is tracked, each market with its own record; no official picks.
const PROP_MK = { sog: { tab: 'SOG', name: 'Shots on goal', stat: 'Shots', note: 'shots', unit: 'SOG', what: 'shots' },
                  pts: { tab: 'Points', name: 'Points', stat: 'Pts', note: 'points', unit: 'pts', what: 'points' },
                  sv: { tab: 'Saves', name: 'Goalie saves', stat: 'Saves', note: 'saves', unit: 'saves', what: 'goalie saves' } };
const nhlProps = mk => S.nhl && (mk === 'pts' ? S.nhl.props_pts : mk === 'sv' ? S.nhl.props_sv : S.nhl.props);
const propMk = ui => ui.grp === 'gk' ? 'sv' : ui.mkt === 'pts' ? 'pts' : 'sog';   // Props: Skaters (SOG / Points) | Goalies (Saves)
const isRung = p => p.kind === 'ladder';   // milestone ladder rung "N+": an over N - 0.5 with no under (Dec 11 2026)
const propBet = (p, side, mk) => isRung(p) ? `${Math.round(p.line + 0.5)}+ ${PROP_MK[mk].unit}` : `${side === 'over' ? 'Over' : 'Under'} ${fmt(p.line, 1)} ${PROP_MK[mk].unit}`;
const propId = (mk, gid, player, p) => `prop-${mk === 'sog' ? '' : mk + '-'}${gid}-${T_(player)}${p && isRung(p) ? '-r' + Math.round(p.line + 0.5) : ''}`;
const propBlendEv = p => has(p.ev_bl_over) ? (has(p.ev_bl_under) ? Math.max(p.ev_bl_over, p.ev_bl_under) : p.ev_bl_over) : null;   // best side's value on the 50/50 blend (rungs: over only)
function propRow(p, evMin, logos, rank, mk) {   // evMin = the pick bar on blended value (ev_min_blend), rank = place in tonight's ranking
  const best = has(p.ev_bl_over) ? (!has(p.ev_bl_under) || p.ev_bl_over >= p.ev_bl_under ? 'over' : 'under') : (has(p.p_over) && p.p_over > 0.5 ? 'over' : 'under');
  const side = p.locked || best, price = side === 'over' ? p.over : p.under, prob = has(p.p_over) ? (side === 'over' ? p.p_over : 1 - p.p_over) : null;
  const val = has(p.ev_bl_over) ? (side === 'over' ? p.ev_bl_over : p.ev_bl_under) : null;
  const hot = p.locked || (has(val) && val >= evMin), pct = x => Math.round(x * 100) + '%', exp = p.exp ?? p.exp_sog;
  const play = !has(exp) ? '<span class="mut small">not projected</span>'
    : hot ? `${rank ? `<span class="pp-rank${rank <= 5 ? ' top' : ''}">#${rank}</span>` : ''}<span class="pp-side on">${isRung(p) ? `${Math.round(p.line + 0.5)}+` : `${side === 'over' ? 'O' : 'U'} ${fmt(p.line, 1)}`} <span class="num">${odds(price)}</span></span><span class="num pos">${has(val) ? sgn(val * 100, 1) + '%' : pct(prob)}</span>${p.locked ? '<span class="pp-lock">Locked</span>' : ''}`
    : `<span class="mut small">${has(val) ? `${side === 'over' ? 'O' : 'U'} ${sgn(val * 100, 1)}%` : has(prob) ? `${side === 'over' ? 'O' : 'U'} ${pct(prob)}` : 'No edge'}</span>`;
  return `<tr class="${hot ? 'hot' : ''}" id="${propId(mk, p.game_id, p.player, p)}">
    <td><div class="pp-pl">${logos[p.team] ? `<img class="logo" src="${esc(logos[p.team])}" alt="">` : ''}<div><b>${esc(p.player)}</b><span class="mut small">${esc(p.team || '')}${p.pos ? ' · ' + esc(p.pos) : ''}${has(p.exp_toi) ? ` · ${Math.round(p.exp_toi)} min` : ''}</span></div></div></td>
    <td class="num pp-line">${isRung(p) ? `${Math.round(p.line + 0.5)}+` : fmt(p.line, 1)}</td>
    <td class="num pp-proj">${has(exp) ? fmt(exp, mk === 'pts' ? 2 : 1) : '—'}</td>
    <td class="num pp-o">${has(p.p_over) ? `<b>${pct(p.p_over)}</b>` : '—'} <span class="mut">DK ${isRung(p) ? (has(p.p_blend_over) ? pct(2 * p.p_blend_over - p.p_over) : '—') : pct(noVig(p.over, p.under))}</span></td>
    <td class="pp-pick">${play}</td></tr>`;
}
function propsResults(P, mk) {
  const r = P.record, n = r.w + r.l;
  const rows = P.history.map(p => `<tr>
      <td class="num">${esc(niceDate(p.game_date, { month: 'short', day: 'numeric' }))}</td>
      <td><b>${esc(p.player)}</b> <span class="mut small">${esc(p.team)} vs ${esc(p.team === p.home_abbrev ? p.away_abbrev : p.home_abbrev)}</span>
        <div class="mut small">${propBet(p, p.side, mk)} ${odds(p.price)} · proj ${fmt(p.exp ?? p.exp_sog, mk === 'pts' ? 2 : 1)} · ${sgn(p.ev * 100, 1)}% value</div></td>
      <td class="num">${has(p.stat ?? p.sog) ? (p.stat ?? p.sog) : '—'}</td>
      <td>${p.result ? `<span class="res ${p.result === 'V' ? 'P' : p.result}">${p.result === 'V' ? 'Void' : p.result}</span>` : '<span class="mut">Pending</span>'}</td>
      <td class="num ${p.result && p.result !== 'V' ? (p.units_won >= 0 ? 'pos' : 'neg') : 'mut'}">${p.result && p.result !== 'V' ? sgn(p.units_won, 2) + 'u' : '—'}</td></tr>`).join('')
    || '<tr><td colspan="5" class="mut">No props locked yet.</td></tr>';
  return `<div class="strip"><div class="stat"><div class="k">Beta props</div><div class="v num">${n ? `${r.w}-${r.l}` : '—'}</div>
      <div class="d">${n ? `${fmt(r.w / n * 100, 0)}% · <span class="${r.units >= 0 ? 'pos' : 'neg'}">${sgn(r.units, 2)}u</span> · ROI ${sgn(r.units / r.risked * 100, 1)}%` : 'no graded props yet'}${r.pending ? ` · ${r.pending} pending` : ''}</div></div></div>
    <div class="panel"><div class="table-wrap"><table><thead><tr><th>Date</th><th>Play</th><th>${PROP_MK[mk].stat}</th><th>Result</th><th>Units</th></tr></thead>
      <tbody>${rows}</tbody></table></div></div>`;
}
function renderNHLProps() {
  const ui = S.ui.nhlProps = S.ui.nhlProps || { view: 'value' };   // opens on tonight's picks, best first
  const mk = propMk(ui), M = PROP_MK[mk], P = nhlProps(mk);
  const grp = `<div class="pp-mkt pp-grp">${[['sk', 'Skaters'], ['gk', 'Goalies']].map(([k, l]) => `<button type="button" class="pp-mt${(ui.grp === 'gk' ? 'gk' : 'sk') === k ? ' on' : ''}" data-pg="${k}">${l}</button>`).join('')}</div>`;
  const tabs = grp + (mk === 'sv' ? '' : `<div class="pp-mkt">${['sog', 'pts'].map(k => `<button type="button" class="pp-mt${k === mk ? ' on' : ''}" data-pm="${k}">${PROP_MK[k].tab}</button>`).join('')}</div>`);
  const head = sub => `<div class="page-head"><div><h1>NHL <em>props</em> <span class="tag beta">BETA</span></h1>${sub ? `<div class="sub">${sub}</div>` : ''}</div></div>${nhlViews('props')}${tabs}${nhlScoreboard('props')}`;
  const wire = () => { $app.querySelectorAll('[data-pm]').forEach(b => b.onclick = () => { ui.mkt = b.dataset.pm; renderNHLProps(); });
    $app.querySelectorAll('[data-pg]').forEach(b => b.onclick = () => { ui.grp = b.dataset.pg; renderNHLProps(); }); };
  if (!P) { $app.innerHTML = `${head('')}<div class="empty">${M.name} props are built at the next NHL run.</div>`; wire(); return; }
  const L = S.off.nhl ? [] : P.slate || [], logos = P.logos || {}, evMin = P.ev_min_blend ?? 0.05;
  const sideP = p => has(p.ev_bl_over) ? (p.locked ? (p.locked === 'over' ? p.ev_bl_over : p.ev_bl_under) : propBlendEv(p)) : -1;
  const isVal = p => p.locked || sideP(p) >= evMin;   // 5%+ value on the 50/50 blend of our chance and DraftKings'
  // one play per player: the locked row, else his best (main line or one ladder rung), best value first
  const seen = new Set(), ranked = L.filter(isVal).sort((x, y) => (y.locked ? 9 : sideP(y)) - (x.locked ? 9 : sideP(x)))
    .filter(p => { const k = p.game_id + '|' + p.player; if (seen.has(k)) return false; seen.add(k); return true; })
    .sort((x, y) => sideP(y) - sideP(x));
  const rankOf = new Map(ranked.map((p, i) => [p, i + 1])), inRank = new Set(ranked);
  const nVal = ranked.length, r = P.record;
  const chips = [['value', `Picks (${nVal})`], ['all', `All (${L.filter(p => !isRung(p) || inRank.has(p)).length})`], ['results', 'Results']]
    .map(([k, l]) => `<button class="chip${ui.view === k ? ' on' : ''}" data-pv="${k}">${l}</button>`).join('');
  const thead = '<thead><tr><th>Player</th><th class="num">Line</th><th class="num">Proj</th><th class="num pp-o">Over %</th><th>Play</th></tr></thead>';
  let body;
  if (ui.view === 'results') body = propsResults(P, mk);
  else if (S.off.nhl) body = `<div class="empty">${S.off.nhl}.</div>`;
  else {
    const show = ui.view === 'value' ? ranked : L.filter(p => !isRung(p) || inRank.has(p));   // ladder rungs only when they're the pick
    if (ui.view === 'value') {   // one list, highest % first: most people play the top 3-5
      body = ranked.length ? `<div class="pp-game"><div class="pp-gh"><b>Tonight's ${M.what} props, best first</b><span class="mut small">top 5 highlighted</span></div>
        <div class="table-wrap"><table class="pp-table">${thead}
        <tbody>${ranked.map(p => propRow(p, evMin, logos, rankOf.get(p), mk)).join('')}</tbody></table></div></div>` : `<div class="empty">No ${M.what} props with ${Math.round(evMin * 100)}%+ value yet.</div>`;
    } else {
    const games = [...new Map(L.map(p => [p.game_id, p])).values()].sort((x, y) => (x.start_utc || '').localeCompare(y.start_utc || ''));
    const best = p => p.locked ? 9 : sideP(p);
    body = games.map(g => {
      const rows = show.filter(p => p.game_id === g.game_id).sort((x, y) => best(y) - best(x));
      if (!rows.length) return '';
      return `<div class="pp-game"><div class="pp-gh">${logos[g.away_abbrev] ? `<img class="logo" src="${esc(logos[g.away_abbrev])}" alt="">` : ''}<b>${esc(g.away_abbrev)}</b><span class="mut">@</span>${logos[g.home_abbrev] ? `<img class="logo" src="${esc(logos[g.home_abbrev])}" alt="">` : ''}<b>${esc(g.home_abbrev)}</b><span class="mut small">${esc(etTime(g.start_utc))}</span></div>
        <div class="table-wrap"><table class="pp-table">${thead}<tbody>${rows.map(p => propRow(p, evMin, logos, rankOf.get(p), mk)).join('')}</tbody></table></div></div>`;
    }).join('') || `<div class="empty">No DraftKings ${M.what} lines posted yet.</div>`;
    }
  }
  const day = L.length ? niceDate(L[0].game_date, { month: 'short', day: 'numeric' }) : '';
  $app.innerHTML = `${head(`${M.name}${day ? ' · ' + esc(day) : ''}${r && r.w + r.l ? ` · beta record ${r.w}-${r.l}, <span class="${r.units >= 0 ? 'pos' : 'neg'}">${sgn(r.units, 2)}u</span>` : ''}`)}
    <p class="pr-intro mut">Our projected ${M.what} vs DraftKings. Picks = ${Math.round(evMin * 100)}%+ value on a 50/50 blend of our chance and DraftKings', best first.</p>
    <div class="controls">${chips}</div>${body}`;
  $app.querySelectorAll('[data-pv]').forEach(b => b.onclick = () => { ui.view = b.dataset.pv; renderNHLProps(); });
  wire();
}
// Results: every beta pick from the current model, newest first, with record / units / ROI by market
function renderNHLResults() {
  if (!S.nhl) { renderSoon('nhl'); return; }
  const H = S.nhl.history || [];
  // Today: one record for today's game picks, with a dropdown by bet type (props keep their own page)
  const todayBox = () => {
    const day = nhlDay(), g = H.filter(p => p.game_date === day);
    const rows = [['Moneyline', g.filter(p => p.market === 'ml')], ['Total', g.filter(p => p.market === 'total')], ['Puck line', g.filter(p => p.market === 'pl')],
                  ['Regulation', g.filter(p => p.market === 'reg')]].filter(([, ps]) => ps.length);
    const line = ps => { const s = tally(ps), n = s.w + s.l;
      return `<b class="num">${n + s.p ? `${s.w}-${s.l}${s.p ? '-' + s.p : ''}` : '—'}</b> <span class="num ${s.units >= 0 ? 'pos' : 'neg'}">${n ? sgn(s.units, 2) + 'u' : ''}</span>${s.pend ? ` <span class="mut">· ${s.pend} pending</span>` : ''}`; };
    if (!rows.length) return '';
    return `<div class="today-rec"><div class="tr-h"><span class="sb-t">Today</span><span class="mut">${esc(niceDate(day, { weekday: 'short', month: 'short', day: 'numeric' }))}</span></div>
      <div class="tr-v">${line(g)}</div>
      <details class="tr-d"><summary>By bet ▾</summary>${rows.map(([lab, ps]) => `<div class="tr-r"><span>${lab}</span><span>${line(ps)}</span></div>`).join('')}</details></div>`;
  };
  const tally = ps => { const s = { w: 0, l: 0, p: 0, units: 0, risked: 0, pend: 0 };
    for (const p of ps) { if (!p.result) { s.pend++; continue; }
      p.result === 'W' ? s.w++ : p.result === 'L' ? s.l++ : s.p++;
      s.units += p.units_won || 0; if (p.result !== 'P') s.risked += p.units || 1; }
    return s; };
  const tile = (label, ps) => { const s = tally(ps), n = s.w + s.l;
    return `<div class="stat"><div class="k">${label}</div>
      <div class="v num">${n + s.p ? `${s.w}-${s.l}${s.p ? '-' + s.p : ''}` : '—'}</div>
      <div class="d">${n ? `${fmt(s.w / n * 100, 0)}% · <span class="${s.units >= 0 ? 'pos' : 'neg'}">${sgn(s.units, 2)}u</span> · ROI ${sgn(s.units / s.risked * 100, 1)}%` : 'no graded picks yet'}${s.pend ? ` · ${s.pend} pending` : ''}</div></div>`; };
  const rows = H.map(p => `<tr>
      <td class="num">${esc(niceDate(p.game_date, { month: 'short', day: 'numeric' }))}</td>
      <td>${esc(p.away_abbrev)} <span class="mut">@</span> ${esc(p.home_abbrev)}${p.score ? ` <span class="mut num">${esc(p.score)}</span>` : ''}</td>
      <td>${esc(p.label)}${has(p.good_til) ? ` <span class="tag good-til">Good til ${p.good_til > 0 ? '+' : ''}${p.good_til}</span>` : ''}
        <div class="mut small">${NHL_MKT[p.market] || p.market} · ${fmt(p.prob * 100, 0)}% to win · locked ${esc(nhlTime(p.locked_utc))}</div>${p.goalie_note ? `<div class="mut small">⚠ ${esc(p.goalie_note)}</div>` : ''}</td>
      <td class="num">${sgn(p.ev * 100, 1)}%</td>
      <td>${p.result ? `<span class="res ${p.result}">${p.result}</span>` : '<span class="mut">Pending</span>'}</td>
      <td class="num ${p.result ? (p.units_won >= 0 ? 'pos' : 'neg') : 'mut'}">${p.result ? sgn(p.units_won, 2) + 'u' : '—'}</td></tr>`).join('')
    || `<tr><td colspan="6" class="mut">No beta picks yet for this model. Picks lock once the model sees value with the expected goalies (a pick stands if a different goalie starts): moneyline 1%+ on the 50/50 blend with the market, totals 1%+, puck line 6%+, regulation 3%+.</td></tr>`;
  $app.innerHTML = `
    <div class="page-head"><div><h1>NHL <em>results</em> <span class="tag beta">BETA</span></h1>
      <div class="sub">Beta picks${S.nhl.model_version ? ` from model ${esc(S.nhl.model_version)}` : ''} · 1 unit each · not official picks</div></div></div>
    ${nhlViews('results')}
    ${todayBox()}
    <div class="strip">${tile('All beta picks', H)}${tile('Moneyline', H.filter(p => p.market === 'ml'))}${tile('Totals', H.filter(p => p.market === 'total'))}${tile('Puck line', H.filter(p => p.market === 'pl'))}${tile('Regulation', H.filter(p => p.market === 'reg'))}</div>
    <div class="panel"><h2>Pick history <small>newest first</small></h2>
      <div class="table-wrap"><table><thead><tr><th>Date</th><th>Game</th><th>Pick</th><th>Value</th><th>Result</th><th>Units</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
      <div class="body mut small">Value = expected return per 1 unit at the locked price if our odds are right. The record starts over when the model changes, so it only reflects the current model.</div></div>`;
}
function nhlHomeCard() {
  const s = SPORTS.nhl, gs = nhlToday();
  if (!gs.length) return `<a class="sport-card soon" href="#/nhl"><div class="sc-head"><span class="sc-icon">${s.icon}</span><span class="sc-name">${s.name}</span><span class="sc-status">${s.status}</span></div><div class="sc-note mut">${s.note}</div></a>`;
  const val = gs.filter(g => [g.away.ev, g.home.ev, g.ev_over, g.ev_under].some(v => has(v) && v > 0.03)).length;
  const conf = gs.reduce((n, g) => n + [g.away, g.home].filter(x => x.goalie && x.goalie.status === 'Confirmed').length, 0);
  return `<a class="sport-card" href="#/nhl"><div class="sc-head"><span class="sc-icon">${s.icon}</span><span class="sc-name">${s.name}</span><span class="sc-status beta">Beta</span></div>
    <div class="sc-today"><b class="num">${gs.length}</b> games ${niceDate(gs[0].date) } · <b class="num">${val}</b> with model value (3%+) · <b class="num">${conf}</b>/${gs.length * 2} goalies confirmed</div>
    <div class="sc-note">Beta picks: ${S.nhl.record ? nhlRec(S.nhl.record.all) : '<span class="mut">none yet</span>'} <span class="mut">· not official</span></div><div class="sc-go">Open NHL →</div></a>`;
}
window.addEventListener('hashchange', route);

/* ================= PICKS (v3 only) ================= */
// Picks is a pre-game view: the model runs once and posts its picks, so cards show predictions only
// (no final scores or live status). The official pick boxes show W/L once graded (live for today).
/* Shared card pieces (Picks and 1H cards use the same layout) */
const has = x => x !== null && x !== undefined;
const cardTop = (g, showDate) => `<span>${showDate ? esc(niceDate(g.date)) + ' · ' : ''}${esc(etTime(g.time))}${g.neutral ? ' · Neutral' : ''}</span>`;
// Team row: logo, name + KenPom rank, record/conference, projected score (null = '—')
function gcRow(side, score, hi = false) {
  const t = team(side.id);
  const href = t ? `href="#/cbb/team/${side.id}"` : '';
  return `<div class="gc-team${hi ? ' bet-side' : ''}">${logo(side)}
    <div style="min-width:0"><a ${href} class="tname">${esc(shortName(side))}${t ? `<span class="gc-rk">#${t.kenpom.rank}</span>` : ''}</a>
    <div class="tmeta">${esc(side.record || (t && t.record) || '')}${t ? ' · ' + esc(t.conf) : ''}</div></div>
    <div class="gc-score num">${has(score) ? fmt(score) : '—'}</div></div>`;
}
const gcTeams = (g, head, away, home, hiHome = null) =>
  `<div class="gc-teams"><div class="gc-head">${head}</div>${gcRow(g.away, away, hiHome === false)}${gcRow(g.home, home, hiHome === true)}</div>`;
// Two-sided chance bar; v3's favored side in purple
function gcWin(g, label, pHome) {
  const pAway = 1 - pHome, pct = p => Math.round(p * 100) + '%';
  return `<div class="gc-win"><div class="gc-win-k"><span><b class="num">${pct(pAway)}</b> ${esc(shortName(g.away))}</span>
      <span class="mut">${label}</span><span>${esc(shortName(g.home))} <b class="num">${pct(pHome)}</b></span></div>
    <div class="gc-bar"><span class="${pAway > pHome ? 'fav' : 'dog'}" style="width:${pAway * 100}%"></span><span class="${pHome >= pAway ? 'fav' : 'dog'}" style="flex:1"></span></div></div>`;
}
// Market | Model | Gap table; rows = [label, market, model, isSpread, extra html after the label]; gap = model - market
function gcMarket(rows, foot = '') {
  const show = (x, sp) => !has(x) ? '—' : sp ? (Math.abs(x) < 0.05 ? 'PK' : sgn(x)) : fmt(x);
  return `<div class="gc-market"><div class="gc-mrow gc-mhead"><span></span><span>Market</span><span>Model</span><span>Gap</span></div>
    ${rows.map(([label, market, model, sp, extra = '']) => {
      const gap = has(market) && has(model) ? model - market : null;
      return `<div class="gc-mrow"><span>${label}${extra}</span><span class="num">${show(market, sp)}</span>
        <span class="num gc-model">${show(model, sp)}</span><span class="num">${has(gap) ? sgn(gap) : '—'}</span></div>`;
    }).join('')}${foot}</div>`;
}

/* Players v3's availability feature treated as out (missed the team's last game; 8%+ of team points).
   Built by BuildSite.add_out_tags from games before the game date, so it shows what the model ran with. */
function outTag(g) {
  if (!g.out) return '';
  const who = p => `${esc(p.name)} <span class="num">${fmt(p.ppg)}</span> ppg (${p.pct}%)${p.reason ? ` <span class="why">· ${esc(p.reason)}</span>` : ''}`;
  const rows = ['away', 'home'].filter(s => g.out[s] && g.out[s].length)
    .map(s => `<div><b>${esc(shortName(g[s]))}:</b> ${g.out[s].map(who).join(', ')}</div>`).join('');
  return rows ? `<div class="gc-out"><div class="h">Missed last game</div>${rows}</div>` : '';
}

function gameCard(g, showDate = false) {
  const v3 = g[OFFICIAL], bet = betOf(g, OFFICIAL), ouBet = betOf(g, OFFICIAL, 'ou');
  const hasPred = v3 && has(v3.home);
  let body;
  if (!v3) {
    body = '<div class="gc-none mut">No v3 prediction for this game</div>';
  } else {
    // Win chance from v3's margin (same logistic as TrainModel: 1 / (1 + e^(-margin/10)))
    // Market vs model: home team's spread (negative = favored) and the total
    body = gcWin(g, 'Win chance', 1 / (1 + Math.exp(-v3.margin / 10))) + gcMarket([
      [esc(shortName(g.home)) + ' spread', g.spread, -v3.margin, true],
      ['Total', g.total_line, hasPred ? v3.home + v3.away : null, false]]);
  }
  let banner = '';
  if (bet) {
    banner += `<div class="official-banner">
      <div class="ob-top"><span class="ob-label">OFFICIAL PICK · ATS</span>${retroTag(bet)}${pickChip(g, 'ats')}</div>
      <div class="ob-pick">${esc(bet.label)}</div>
      <div class="ob-meta num">${fmt(shownProb(bet.prob, 'ats') * 100, 0)}% to cover · edge ${fmt(bet.edge)} · ${fmt(bet.units, 0)}U</div></div>`;
  }
  if (ouBet) {
    banner += `<div class="official-banner">
      <div class="ob-top"><span class="ob-label">OFFICIAL PICK · O/U</span>${retroTag(ouBet)}${pickChip(g, 'ou')}</div>
      <div class="ob-pick">${esc(ouBet.label)}</div>
      <div class="ob-meta num">${fmt(shownProb(ouBet.prob, 'ou') * 100, 0)}% · edge ${fmt(ouBet.edge)} pts · ${fmt(ouBet.units, 0)}U</div></div>`;
  }
  // Collapsible model breakdown: how v3's two halves see the margin and the total
  let breakdown = '';
  if (v3 && has(v3.box) && has(v3.kp)) {
    const share = Math.round((v3.box_share || 0) * 100);
    const totals = has(v3.box_total) && has(v3.kp_total)
      ? `<div>Total: KenPom <b class="num">${fmt(v3.kp_total)}</b> · box <b class="num">${fmt(v3.box_total)}</b></div>` : '';
    breakdown = `<details class="gc-more"><summary><span class="caret">▾</span> Model breakdown</summary>
      <div class="blendbar">Home margin: box-score model <b class="num">${sgn(v3.box)}</b> · KenPom model <b class="num">${sgn(v3.kp)}</b> · ${share}% box
        <div class="bar"><span style="width:${share}%"></span></div>${totals}</div></details>`;
  }
  return `<div class="card${bet || ouBet ? ' official' : ''}" id="${cardId(g)}"><div class="card-top">${cardTop(g, showDate)}</div>
    <div data-fs="${cardId(g)}">${cbbFinalBar(g)}</div>
    ${gcTeams(g, 'Projected score', hasPred ? v3.away : null, hasPred ? v3.home : null, bet ? bet.side === 'home' : null)}
    ${body}${outTag(g)}${banner}${breakdown}</div>`;
}

/* Date pickers on Picks and 1H show only the 3 most recent days (today and the two before).
   Season records still use every game in S.games. */
const DAYS_SHOWN = 3;
const recentDates = () => [...new Set([...S.games.map(g => g.date), ...(S.off.cbb ? [S.meta.today] : [])])].filter(d => d <= S.meta.today).sort().reverse().slice(0, DAYS_SHOWN);
const dayBefore = ymd => { const d = new Date(ymd + 'T12:00:00Z'); d.setUTCDate(d.getUTCDate() - 1); return d.toISOString().slice(0, 10); };

function renderPicks() {
  const dates = recentDates();
  const ui = S.ui.picks = S.ui.picks || { date: dates.includes(S.meta.today) ? S.meta.today : dates[0], filter: 'all' };
  const day = S.games.filter(g => g.date === ui.date);
  const off = ui.date === S.meta.today && S.off.cbb;
  const isPick = g => !!(betOf(g, OFFICIAL) || betOf(g, OFFICIAL, 'ou'));
  const picks = day.filter(isPick);
  const nAts = day.filter(g => betOf(g, OFFICIAL)).length, nOu = day.filter(g => betOf(g, OFFICIAL, 'ou')).length;
  const v3Ran = (S.meta.v3_dates || []).includes(ui.date) || day.some(g => g[OFFICIAL]);
  // Search filters the selected day's games only.
  // Games are in tip-off order; official picks stay in place (highlighted, not moved to the top).
  const q = (ui.q || '').trim().toLowerCase();
  const matches = g => [g.home, g.away].some(s => [s.name, s.short, shortName(s)].some(n => (n || '').toLowerCase().includes(q)));
  let gs = q ? day.filter(matches) : day;
  if (ui.filter === 'picks') gs = gs.filter(isPick);
  gs = [...gs].sort((a, b) => (a.time || '').localeCompare(b.time || ''));
  const season = betStats(OFFICIAL, S.games), seasonOu = betStats(OFFICIAL, S.games, 'ou');
  // Season record boxes open to show the last 5 graded official picks of that market (#25)
  const recent = mk => {
    const done = S.games.filter(g => betOf(g, OFFICIAL, mk) && betResult(g, OFFICIAL, mk))
      .sort((a, b) => b.date.localeCompare(a.date) || (b.time || '').localeCompare(a.time || '')).slice(0, 5);
    if (!done.length) return '<div class="mut small">No graded picks yet.</div>';
    return done.map(g => { const b = betOf(g, OFFICIAL, mk), r = betResult(g, OFFICIAL, mk);
      return `<div class="recent-row"><span class="res ${r}">${r === 'P' ? 'P' : r}</span><span class="rr-pick">${esc(b.label)}</span>
        <span class="mut small num">${niceDate(g.date, { month: 'short', day: 'numeric' })} · ${g.final.away}-${g.final.home}</span></div>`; }).join('');
  };
  const tracker = (label, s, mk) => `<details class="stat tracker"><summary><div class="k">${label} record <span class="caret">▾</span></div><div class="v num">${recStr(s)}</div>
      <div class="d">${s.pct === null ? (s.bets ? s.bets + ' pending' : 'no graded picks yet') : `${fmt(s.pct)}% · <span class="${s.units >= 0 ? 'pos' : 'neg'}">${unitsStr(s.units)}</span> · ${s.bets} bets`}</div></summary>
      <div class="recent"><div class="mut small">Last 5 graded</div>${recent(mk)}</div></details>`;
  // Today's plays (#26): every official pick for the selected day, collapsible; tap one to jump to its game
  const plays = [...picks].sort((a, b) => (a.time || '').localeCompare(b.time || ''))
    .flatMap(g => ['ats', 'ou'].map(mk => ({ g, mk, b: betOf(g, OFFICIAL, mk) })).filter(x => x.b));
  const playsOpen = lsGet('cbb.playsOpen') === '1';          // collapsed until the viewer opens it
  // Short pick text so the line always fits on a phone: "Penn State −17.5", "UNDER 169.5"
  const shortPick = (g, mk, b) => {
    if (mk === 'ou' || g.spread === null || g.spread === undefined) return b.label;
    const home = b.side === 'home', line = home ? g.spread : -g.spread;
    return `${shortName(home ? g.home : g.away)} ${line === 0 ? 'PK' : fmtLine(line)}`;
  };
  const playsBar = plays.length ? `<details class="plays" id="plays" ${playsOpen ? 'open' : ''}>
      <summary><span class="plays-title">${ui.date === S.meta.today ? "Today's plays" : 'Plays'}</span>
        <span class="mut num">${plays.length} · ${nAts} ATS · ${nOu} O/U</span><span class="caret">▾</span></summary>
      <div class="play-list">${plays.map(({ g, mk, b }) => `<button class="play-row" data-card="${cardId(g)}">
        <span class="tag mk-${mk}">${MARKETS[mk].label}</span>
        <span class="pr-main"><span class="pr-pick">${esc(shortPick(g, mk, b))} ${pickChip(g, mk)}</span>
          <span class="pr-sub">${esc(etTime(g.time).replace(' ET', ''))} · ${esc(shortName(g.away))} ${g.neutral ? 'vs' : '@'} ${esc(shortName(g.home))}</span></span>
        <span class="pr-prob num">${fmt(shownProb(b.prob, mk) * 100, 0)}%</span></button>`).join('')}</div></details>` : '';
  $app.innerHTML = `
    <div class="page-head"><div><h1>${ui.date === S.meta.today ? "Tonight's Games" : 'Games'}</h1>
      <div class="sub">${niceDate(ui.date, { weekday: 'long', month: 'long', day: 'numeric' })}${off ? '' : ` · ${day.length} games · official picks are v3 bets the model rates ${fmt((S.meta.bet_threshold || .6) * 100, 0)}%+ · % shown is the track-record chance`}</div></div>
      <select class="select" id="date">${dates.map(d => `<option value="${d}" ${d === ui.date ? 'selected' : ''}>${niceDate(d)}</option>`).join('')}</select></div>
    ${v3Ran || off ? '' : `<div class="notice">v3 picks unavailable for this day${S.meta.box_through ? ` (box-score data through ${esc(niceDate(S.meta.box_through))})` : ''}.</div>`}
    ${playsBar}
    ${recBar('picks')}
    <div class="controls"${off ? ' style="display:none"' : ''}>
      <button class="chip ${ui.filter === 'all' ? 'on' : ''}" data-f="all">All games <span class="mut">${day.length}</span></button>
      <button class="chip ${ui.filter === 'picks' ? 'on' : ''}" data-f="picks">Official picks only <span class="mut">${picks.length}</span></button>
      <span class="spacer"></span>
      <input class="search" id="gq" type="search" placeholder="Search teams…" value="${esc(ui.q || '')}" aria-label="Search teams">
    </div>
    ${q ? `<div class="mut small" style="margin:-6px 0 10px">${gs.length} game${gs.length === 1 ? '' : 's'} matching “${esc(ui.q)}” on this day</div>` : ''}
    ${gs.length ? `<div class="cards">${gs.map(g => gameCard(g, false)).join('')}</div>` : `<div class="empty">${off ? off + '.' : q ? `No games on this day match “${esc(ui.q)}”.` : ui.filter === 'picks' ? 'No official picks this day.' : 'No games this day.'}</div>`}`;
  document.getElementById('date').onchange = e => { ui.date = e.target.value; renderPicks(); };
  document.querySelectorAll('[data-f]').forEach(b => b.onclick = () => { ui.filter = b.dataset.f; renderPicks(); });
  const gq = document.getElementById('gq');
  gq.oninput = e => { ui.q = e.target.value; const pos = e.target.selectionStart; renderPicks();
    const n = document.getElementById('gq'); n.focus(); n.setSelectionRange(pos, pos); };
  const pl = document.getElementById('plays');
  if (pl) pl.ontoggle = () => lsSet('cbb.playsOpen', pl.open ? '1' : '0');
  document.querySelectorAll('.play-row').forEach(b => b.onclick = () => {
    let card = document.getElementById(b.dataset.card);
    if (!card && (ui.q || ui.filter === 'picks')) { ui.q = ''; ui.filter = 'all'; renderPicks(); card = document.getElementById(b.dataset.card); }
    if (!card) return;
    card.scrollIntoView({ behavior: 'smooth', block: 'center' });
    card.classList.remove('flash'); void card.offsetWidth; card.classList.add('flash');
  });
}

/* ================= 1H (v3 first-half predictions; display only, no bets) ================= */
// 1H margin = v3 margin x measured first-half share; 1H total blends v3's total x first-half scoring share
// with a direct first-half model (ModelV3.predict_h1). Pre-game view, like Games.
// Chance to lead at the half: Phi(1H margin / H1_MARGIN_SD); 9.3 = v3 1H margin RMSE in the 2024-26 backtests
const H1_MARGIN_SD = 9.3;
function h1Card(g, showDate = false) {
  const v3 = g[OFFICIAL], k = g.k1h || {};
  const ok = v3 && has(v3.h1_home);
  const pm = ok ? v3.h1_home - v3.h1_away : null, pt = ok ? v3.h1_home + v3.h1_away : null;   // home 1H margin, 1H total
  let body;
  if (!ok) {
    body = '<div class="gc-none mut">No first-half prediction for this game</div>';
  } else {
    const L = kalshiLeans(g) || {};
    const chip = x => x && x.result ? ` <span class="res ${x.result}">${x.result}</span>` : '';
    const srcs = [...new Set([k.src_m, k.src_t].filter(Boolean))].join(' / ');
    body = gcWin(g, 'Lead at half', normCdf(pm / H1_MARGIN_SD)) + gcMarket([
      [esc(shortName(g.home)) + ' 1H spread', has(k.margin) ? -k.margin : null, -pm, true, chip(L.spread)],
      ['1H total', has(k.total) ? k.total : null, pt, false, chip(L.total)]],
      srcs ? `<div class="gc-src mut small">1H line: ${esc(srcs)}</div>` : '');
  }
  const p = h1Pick(g);
  const banner = p ? `<div class="official-banner h1-banner">
      <div class="ob-top"><span class="ob-label">OFFICIAL 1H O/U</span>${pickChip(g, 'h1')}</div>
      <div class="ob-pick">1H ${p.over ? 'OVER' : 'UNDER'} ${fmt(p.line, 1)}</div>
      <div class="ob-meta num">${fmt(shownProb(p.prob, 'h1') * 100, 0)}% · gap ${fmt(p.edge, 1)} pts · 1U · ${esc(p.src)}</div></div>` : '';
  const full = v3 && has(v3.home) ? `<details class="gc-more"><summary><span class="caret">▾</span> Full game</summary>
      <div class="blendbar">v3 ${esc(shortName(v3.margin >= 0 ? g.home : g.away))} by <b class="num">${fmt(Math.abs(v3.margin))}</b> · total <b class="num">${fmt(v3.home + v3.away)}</b>
        ${has(g.spread) ? ` · market ${esc(shortName(g.home))} ${fmtLine(g.spread)}` : ''}${has(g.total_line) ? ` · O/U ${fmt(g.total_line)}` : ''}</div></details>` : '';
  return `<div class="card${p ? ' h1-edge' : ''}" id="${cardId(g)}"><div class="card-top">${cardTop(g, showDate)}</div>
    <div data-fs="${cardId(g)}|h1">${cbbFinalBar(g, true)}</div>
    ${gcTeams(g, 'Projected 1H score', ok ? v3.h1_away : null, ok ? v3.h1_home : null)}
    ${body}${outTag(g)}${banner}${full}</div>`;
}

/* Official 1H O/U pick (1H tab only; nothing else bets on it). Chance the lean is right =
   Phi(gap / H1_OU_SCATTER); pick at H1_OU_THRESHOLD+. Scatter = sd of (actual 1H total - Kalshi line) in the
   Feb-Apr 2026 backtest; 55% was the best cutoff there (186 picks, 55.4%). Graded at -110, 1 unit. */
const H1_OU_SCATTER = 9.76, H1_OU_THRESHOLD = 0.55;
function normCdf(z) {                            // Abramowitz-Stegun 7.1.26
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z / 2);
  return z >= 0 ? (1 + y) / 2 : (1 - y) / 2;
}
/* Honest display chance (Dec 17 2026). The bet rule's probability (Phi(gap / scatter)) treats the model's whole gap vs
   the line as real; graded games say only part of it holds up. Shown % = Phi(beta * z), z = the rule's z-score.
   Display only: which games are picks is unchanged (still the rule's 60% / 55%). Models tab and calibration panels
   keep the rule's number. beta: ATS 0.30 (live 0.37, 2025-26 0.25), O/U 0.07 (live 0.05, past seasons 0.04-0.10),
   1H 0.47 (best 1H width ~20.7 vs 9.76). */
const SHOW_BETA = { ats: 0.30, ou: 0.07, h1: 0.47 };
function normInv(p) { let lo = -8, hi = 8; for (let i = 0; i < 50; i++) { const m = (lo + hi) / 2; normCdf(m) < p ? lo = m : hi = m; } return (lo + hi) / 2; }
const shownProb = (p, mk) => normCdf(SHOW_BETA[mk] * normInv(p));
const normInvGap = () => {                       // smallest gap that reaches the threshold (for labels)
  let lo = 0, hi = 30;
  for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; normCdf(m / H1_OU_SCATTER) < H1_OU_THRESHOLD ? lo = m : hi = m; }
  return hi;
};
function h1Pick(g) {
  const k = g.k1h, v3 = g[OFFICIAL];
  if (!k || k.total === null || k.total === undefined || !v3 || v3.h1_home === null || v3.h1_home === undefined) return null;
  const pt = v3.h1_home + v3.h1_away, edge = Math.abs(pt - k.total), prob = normCdf(edge / H1_OU_SCATTER);
  if (prob < H1_OU_THRESHOLD) return null;
  const over = pt > k.total, f = g.h1_final, res = f ? (f.home + f.away) - k.total : null;
  return { over, edge, prob, line: k.total, src: k.src_t || 'Kalshi',
           result: res === null ? null : res === 0 ? 'P' : (res > 0) === over ? 'W' : 'L' };
}

/* Kalshi 1H market line (KalshiLines.py) and our lean against it; graded once the half is final. */
function kalshiLeans(g) {
  const k = g.k1h, v3 = g[OFFICIAL];
  if (!k || !v3 || v3.h1_home === null || v3.h1_home === undefined) return null;
  const pm = v3.h1_home - v3.h1_away, pt = v3.h1_home + v3.h1_away, f = g.h1_final;
  const out = {};
  if (k.margin !== null && k.margin !== undefined && pm !== k.margin) {
    const home = pm > k.margin, res = f ? (f.home - f.away) - k.margin : null;
    out.spread = { home, edge: Math.abs(pm - k.margin), result: res === null || res === 0 ? null : ((res > 0) === home ? 'W' : 'L') };
  }
  if (k.total !== null && k.total !== undefined && pt !== k.total) {
    const over = pt > k.total, res = f ? (f.home + f.away) - k.total : null;
    out.total = { over, edge: Math.abs(pt - k.total), result: res === null || res === 0 ? null : ((res > 0) === over ? 'W' : 'L') };
  }
  return out;
}
function renderH1() {
  const dates = recentDates();
  const ui = S.ui.h1 = S.ui.h1 || { date: dates.includes(S.meta.today) ? S.meta.today : dates[0] };
  const day = S.games.filter(g => g.date === ui.date);
  const q = (ui.q || '').trim().toLowerCase();
  const matches = g => [g.home, g.away].some(s => [s.name, s.short, shortName(s)].some(n => (n || '').toLowerCase().includes(q)));
  const off = ui.date === S.meta.today && S.off.cbb;
  const hasH1 = g => g[OFFICIAL] && g[OFFICIAL].h1_home !== null && g[OFFICIAL].h1_home !== undefined;
  let gs = (q ? day.filter(matches) : day).filter(hasH1);
  // Sort: tip time, or biggest O/U / spread gap vs the 1H market (games without a line go last)
  const gap = (g, mk) => { const x = (kalshiLeans(g) || {})[mk]; return x ? x.edge : -1; };
  ui.sort = ui.sort || 'time';
  if (ui.big) gs = gs.filter(g => h1Pick(g));
  const byGap = (a, b) => ui.sort === 'ou' ? gap(b, 'total') - gap(a, 'total') : ui.sort === 'sp' ? gap(b, 'spread') - gap(a, 'spread') : 0;
  gs = [...gs].sort((a, b) => byGap(a, b) || (a.time || '').localeCompare(b.time || ''));
  const nBig = day.filter(hasH1).filter(g => h1Pick(g)).length;
  // Accuracy tracker: every game with a v3 1H prediction and an actual first-half score.
  // Benchmark = "half of v3's full-game prediction"; if we can't beat that, the 1H model adds nothing.
  const graded = S.games.filter(g => hasH1(g) && g.h1_final)
    .sort((a, b) => b.date.localeCompare(a.date) || (b.time || '').localeCompare(a.time || ''));
  const rmse = xs => xs.length ? Math.sqrt(xs.reduce((s, x) => s + x * x, 0) / xs.length) : null;
  const am = g => g.h1_final.home - g.h1_final.away, at = g => g.h1_final.home + g.h1_final.away;
  const pm = g => g[OFFICIAL].h1_home - g[OFFICIAL].h1_away, pt = g => g[OFFICIAL].h1_home + g[OFFICIAL].h1_away;
  const mErr = rmse(graded.map(g => pm(g) - am(g))), tErr = rmse(graded.map(g => pt(g) - at(g)));
  const mHalf = rmse(graded.map(g => g[OFFICIAL].margin / 2 - am(g)));
  const tHalf = rmse(graded.map(g => (g[OFFICIAL].home + g[OFFICIAL].away) / 2 - at(g)));
  const decided = graded.filter(g => am(g) !== 0);
  const leader = decided.length ? decided.filter(g => Math.sign(pm(g)) === Math.sign(am(g))).length / decided.length : null;
  const vs = (ours, half) => ours === null ? '' : `vs ${fmt(half, 2)} for half the full game · <span class="${ours <= half ? 'pos' : 'neg'}">${ours <= half ? 'better' : 'worse'}</span>`;
  const recentRows = graded.slice(0, 8).map(g => `<div class="recent-row"><span class="rr-pick">${esc(shortName(g.away))} ${g.neutral ? 'vs' : '@'} ${esc(shortName(g.home))}</span>
      <span class="mut small num">pred ${fmt(g[OFFICIAL].h1_away, 0)}-${fmt(g[OFFICIAL].h1_home, 0)} · actual ${g.h1_final.away}-${g.h1_final.home} · ${niceDate(g.date, { month: 'short', day: 'numeric' })}</span></div>`).join('');
  const kRec = mk => { const rs = graded.map(g => (kalshiLeans(g) || {})[mk]).filter(x => x && x.result);
    const w = rs.filter(x => x.result === 'W').length; return rs.length ? `${w}-${rs.length - w}` : '—'; };
  // Official 1H O/U picks record (every day, not just the selected one), -110 pricing, 1 unit each
  const picked = S.games.filter(g => h1Pick(g)).map(g => ({ g, p: h1Pick(g) }));
  const done = picked.filter(x => x.p.result);
  const pw = done.filter(x => x.p.result === 'W').length, pl = done.filter(x => x.p.result === 'L').length,
        pp = done.filter(x => x.p.result === 'P').length, pend = picked.length - done.length;
  const pUnits = pw * (100 / 110) - pl, pPct = pw + pl ? pw / (pw + pl) * 100 : null;
  const pRecent = done.sort((a, b) => b.g.date.localeCompare(a.g.date) || (b.g.time || '').localeCompare(a.g.time || '')).slice(0, 5)
    .map(({ g, p }) => `<div class="recent-row"><span class="res ${p.result}">${p.result}</span>
      <span class="rr-pick">1H ${p.over ? 'OVER' : 'UNDER'} ${fmt(p.line, 1)} · ${esc(shortName(g.away))} ${g.neutral ? 'vs' : '@'} ${esc(shortName(g.home))}</span>
      <span class="mut small num">${niceDate(g.date, { month: 'short', day: 'numeric' })} · ${g.h1_final.home + g.h1_final.away}</span></div>`).join('');
  // Yesterday's 1H O/U picks (always the day before today, whatever date is selected)
  const yDate = dayBefore(S.meta.today);
  const yPicks = picked.filter(x => x.g.date === yDate), yDone = yPicks.filter(x => x.p.result);
  const yw = yDone.filter(x => x.p.result === 'W').length, yl = yDone.filter(x => x.p.result === 'L').length,
        yp = yDone.filter(x => x.p.result === 'P').length, yPend = yPicks.length - yDone.length;
  const yUnits = yw * (100 / 110) - yl;
  const yCard = `<div class="stat"><div class="k">Yesterday · ${niceDate(yDate)}</div>
      <div class="v num">${yPicks.length ? `${yw}-${yl}${yp ? '-' + yp : ''}` : '—'}</div>
      <div class="d">${!yPicks.length ? 'no 1H O/U picks' : yw + yl
        ? `${fmt(yw / (yw + yl) * 100)}% · <span class="${yUnits >= 0 ? 'pos' : 'neg'}">${unitsStr(yUnits)}</span>${yPend ? ' · ' + yPend + ' pending' : ''}`
        : yPend + ' pending'}</div></div>`;
  const tracker = `<div class="strip">
      <details class="stat tracker accent h1-rec"><summary><div class="k">1H O/U picks record <span class="caret">▾</span></div>
        <div class="v num">${pw}-${pl}${pp ? '-' + pp : ''}</div>
        <div class="d">${pPct === null ? (pend ? pend + ' pending' : 'no graded picks yet')
          : `${fmt(pPct)}% · <span class="${pUnits >= 0 ? 'pos' : 'neg'}">${unitsStr(pUnits)}</span> · ${pw + pl + pp} picks${pend ? ' · ' + pend + ' pending' : ''}`}
          · ${fmt(H1_OU_THRESHOLD * 100, 0)}%+ (gap ${fmt(normInvGap(), 1)}+)</div></summary>
        <div class="recent"><div class="mut small">Last 5 graded</div>${pRecent || '<div class="mut small">No graded picks yet.</div>'}</div></details>
      ${liveCard('h1')}
      ${yCard}
      ${last7Card('h1')}
      <div class="stat"><div class="k">Graded</div><div class="v num">${graded.length}</div><div class="d">first halves with a v3 prediction</div></div>
      <details class="stat tracker"><summary><div class="k">1H margin error <span class="caret">▾</span></div><div class="v num">${mErr === null ? '—' : fmt(mErr, 2)}</div>
        <div class="d">${mErr === null ? 'no graded games yet' : vs(mErr, mHalf)}</div></summary>
        <div class="recent"><div class="mut small">Last 8 graded</div>${recentRows || '<div class="mut small">No graded games yet.</div>'}</div></details>
      <div class="stat"><div class="k">1H total error</div><div class="v num">${tErr === null ? '—' : fmt(tErr, 2)}</div><div class="d">${tErr === null ? 'backtest ~10.3' : vs(tErr, tHalf)}</div></div>
      <div class="stat"><div class="k">vs 1H market line</div><div class="v num">${kRec('spread')}</div><div class="d">spread lean · total lean ${kRec('total')} · Kalshi, else DraftKings / consensus · from Nov 20, 2026</div></div>
      <div class="stat"><div class="k">1H leader</div><div class="v num">${leader === null ? '—' : fmt(leader * 100, 1) + '%'}</div><div class="d">picked the team ahead at the half · backtest ~67%</div></div>
    </div>`;
  $app.innerHTML = `
    <div class="page-head"><div><h1>First Half</h1>
      <div class="sub">${niceDate(ui.date, { weekday: 'long', month: 'long', day: 'numeric' })}${off ? '' : ` · v3 first-half predictions · official 1H O/U picks at ${fmt(H1_OU_THRESHOLD * 100, 0)}%+ vs the 1H market line`}</div></div>
      <select class="select" id="date">${dates.map(d => `<option value="${d}" ${d === ui.date ? 'selected' : ''}>${niceDate(d)}</option>`).join('')}</select></div>
    ${h1PlaysBar(day, ui)}
    ${recBar('h1')}
    <div class="controls"${off ? ' style="display:none"' : ''}>
      <select class="select" id="h1sort" aria-label="Sort games">
        <option value="time" ${ui.sort === 'time' ? 'selected' : ''}>Sort: Tip time</option>
        <option value="ou" ${ui.sort === 'ou' ? 'selected' : ''}>Sort: Biggest O/U gap</option>
        <option value="sp" ${ui.sort === 'sp' ? 'selected' : ''}>Sort: Biggest spread gap</option></select>
      <button class="chip ${ui.big ? 'on' : ''}" id="h1big">1H O/U picks only <span class="mut">${nBig}</span></button>
      <span class="spacer"></span>
      <input class="search" id="gq" type="search" placeholder="Search teams…" value="${esc(ui.q || '')}" aria-label="Search teams"></div>
    ${gs.length ? `<div class="cards">${gs.map(g => h1Card(g, false)).join('')}</div>`
      : `<div class="empty">${off ? off + '.' : q ? `No first-half predictions on this day match “${esc(ui.q)}”.` : ui.big ? 'No official 1H O/U picks this day.' : 'No first-half predictions for this day (they start Nov 18, 2026).'}</div>`}`;
  document.getElementById('date').onchange = e => { ui.date = e.target.value; renderH1(); };
  document.getElementById('h1sort').onchange = e => { ui.sort = e.target.value; renderH1(); };
  document.getElementById('h1big').onclick = () => { ui.big = !ui.big; renderH1(); };
  const gq = document.getElementById('gq');
  gq.oninput = e => { ui.q = e.target.value; const pos = e.target.selectionStart; renderH1();
    const n = document.getElementById('gq'); n.focus(); n.setSelectionRange(pos, pos); };
  const playsEl = document.getElementById('h1plays');
  if (playsEl) playsEl.ontoggle = () => lsSet('cbb.h1PlaysOpen', playsEl.open ? '1' : '0');
  document.querySelectorAll('.play-row').forEach(b => b.onclick = () => {
    let card = document.getElementById(b.dataset.card);
    if (!card && (ui.q || ui.big)) { ui.q = ''; ui.big = false; renderH1(); card = document.getElementById(b.dataset.card); }
    if (!card) return;
    card.scrollIntoView({ behavior: 'smooth', block: 'center' });
    card.classList.remove('flash'); void card.offsetWidth; card.classList.add('flash');
  });
}

/* 1H "Today's plays" dropdown (same look as the Games tab): every official 1H O/U pick for the day, tap to jump */
function h1PlaysBar(day, ui) {
  const plays = day.map(g => ({ g, p: h1Pick(g) })).filter(x => x.p)
    .sort((a, b) => (a.g.time || '').localeCompare(b.g.time || ''));
  if (!plays.length) return '';
  const open = lsGet('cbb.h1PlaysOpen') === '1';
  return `<details class="plays" id="h1plays" ${open ? 'open' : ''}>
    <summary><span class="plays-title">${ui.date === S.meta.today ? "Today's 1H plays" : '1H plays'}</span>
      <span class="mut num">${plays.length} · 1H O/U</span><span class="caret">▾</span></summary>
    <div class="play-list">${plays.map(({ g, p }) => `<button class="play-row" data-card="${cardId(g)}">
      <span class="tag mk-ou">1H O/U</span>
      <span class="pr-main"><span class="pr-pick">${p.over ? 'OVER' : 'UNDER'} ${fmt(p.line, 1)} ${pickChip(g, 'h1')}</span>
        <span class="pr-sub">${esc(etTime(g.time).replace(' ET', ''))} · ${esc(shortName(g.away))} ${g.neutral ? 'vs' : '@'} ${esc(shortName(g.home))} · ${esc(p.src === 'consensus' ? 'Consensus' : p.src)}</span></span>
      <span class="pr-prob num">${fmt(shownProb(p.prob, 'h1') * 100, 0)}%</span></button>`).join('')}</div></details>`;
}

/* ================= MODELS (analysis of every model's bets) ================= */
const MMK = () => (S.ui.models && S.ui.models.mk) || 'ats';   // market shown on the Models tab
/* Every-game ATS view (secondary): how each model's lean did on every game with a line */
function pick(g, key) {
  const m = g[key];
  if (!m || m.margin === null || g.spread === null || g.spread === undefined) return null;
  const v = m.margin + g.spread;
  if (v === 0) return null;
  const home = v > 0;
  const label = home ? `${shortName(g.home)} ${fmtLine(g.spread)}` : `${shortName(g.away)} ${fmtLine(-g.spread)}`;
  return { home, edge: Math.abs(v), label };
}
function result(g, key) {
  const p = pick(g, key);
  if (!p || !g.final) return null;
  const stored = g[key] && g[key].ats;
  if (stored === 1) return 'W';
  if (stored === 0) return 'L';
  const c = (g.final.home - g.final.away) + g.spread;
  if (c === 0) return 'P';
  return (c > 0) === p.home ? 'W' : 'L';
}
const suCorrect = (g, key) => g.final && g[key] && g[key].margin ? (Math.sign(g[key].margin) === Math.sign(g.final.home - g.final.away)) : null;
function everyGameStats(key) {
  const st = { w: 0, l: 0, su: [0, 0], err: [] };
  for (const g of S.games) {
    if (!g[key] || !g.final) continue;
    const s = suCorrect(g, key);
    if (s !== null) { st.su[0] += s ? 1 : 0; st.su[1] += 1; }
    if (g[key].margin !== null) st.err.push(Math.abs(g[key].margin - (g.final.home - g.final.away)));
    const r = result(g, key);
    if (r === 'W') st.w++; else if (r === 'L') st.l++;
  }
  st.mae = st.err.length ? st.err.reduce((a, b) => a + b, 0) / st.err.length : null;
  return st;
}

function unitsChart(stats) {
  const dates = [...new Set(Object.values(stats).flatMap(s => Object.keys(s.daily)))].sort();
  if (dates.length < 2) return '<div class="empty">The chart appears once there are two graded days.</div>';
  const series = MODELS.map(m => {
    const daily = stats[m.key].daily, first = dates.findIndex(d => daily[d] !== undefined);
    let c = 0;
    return { m, pts: dates.map((d, i) => { if (daily[d] !== undefined) c += daily[d]; return first === -1 || i < first ? null : c; }) };
  });
  const all = series.flatMap(s => s.pts.filter(v => v !== null)).concat([0]);
  const lo = Math.floor(Math.min(...all) - 1), hi = Math.ceil(Math.max(...all) + 1);
  const W = 1000, H = 260, P = { l: 48, r: 16, t: 14, b: 28 };
  const x = i => P.l + i / (dates.length - 1) * (W - P.l - P.r);
  const y = v => P.t + (hi - v) / (hi - lo) * (H - P.t - P.b);
  const ticks = [...new Set([lo, Math.round((lo + hi) / 2), hi])];
  const lines = series.map(s => {
    const pts = s.pts.map((v, i) => v === null ? null : [x(i), y(v)]).filter(Boolean);
    if (!pts.length) return '';
    const end = pts[pts.length - 1];
    return `<polyline fill="none" stroke="${s.m.color}" stroke-width="2.5" stroke-linejoin="round" points="${pts.map(p => p.map(n => n.toFixed(1)).join(',')).join(' ')}"/>
      <circle cx="${end[0].toFixed(1)}" cy="${end[1].toFixed(1)}" r="4" fill="${s.m.color}"/>`;
  }).join('');
  const xl = [...new Set([0, Math.floor((dates.length - 1) / 2), dates.length - 1])].map(i =>
    `<text x="${x(i)}" y="${H - 8}" fill="#5c6b7a" font-size="12" text-anchor="middle">${niceDate(dates[i], { month: 'short', day: 'numeric' })}</text>`).join('');
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Cumulative units by model">
    ${ticks.map(v => `<line x1="${P.l}" x2="${W - P.r}" y1="${y(v)}" y2="${y(v)}" stroke="#1f2b38"/><text x="${P.l - 8}" y="${y(v) + 4}" fill="#5c6b7a" font-size="12" text-anchor="end">${v > 0 ? '+' : ''}${v}u</text>`).join('')}
    <line x1="${P.l}" x2="${W - P.r}" y1="${y(0)}" y2="${y(0)}" stroke="#2a3a4b" stroke-dasharray="4 4"/>
    ${lines}${xl}</svg>`;
}

/* rows of [label, test(bet)] -> table of each model's record in each bucket */
function bucketTable(title, sub, buckets, valueLabel) {
  const cell = (key, test) => {
    const gs = S.games.filter(g => { const b = betOf(g, key, MMK()); return b && test(b); });
    const s = betStats(key, gs, MMK());
    if (!s.bets) return '<td class="mut">—</td>';
    return `<td class="num">${recStr(s)}${s.n ? ` <span class="mut">${fmt(s.pct, 0)}%</span>` : ''}${s.pending ? ` <span class="mut">+${s.pending}</span>` : ''}
      <div class="${s.units >= 0 ? 'pos' : 'neg'} small">${s.n ? unitsStr(s.units) : ''}</div></td>`;
  };
  return `<div class="panel"><h2>${title} <small>${sub}</small></h2><div class="table-wrap"><table>
    <thead><tr><th>${valueLabel}</th>${MODELS.map(m => `<th style="color:${m.color}">${m.label}</th>`).join('')}</tr></thead>
    <tbody>${buckets.map(([lab, test]) => `<tr><td>${lab}</td>${MODELS.map(m => cell(m.key, test)).join('')}</tr>`).join('')}</tbody></table></div></div>`;
}

function calibrationPanel() {
  const buckets = [[60, 65], [65, 70], [70, 80], [80, 101]];
  const rows = buckets.map(([lo, hi]) => {
    const cells = MODELS.map(m => {
      const gs = S.games.filter(g => { const b = betOf(g, m.key, MMK()); return b && b.prob * 100 >= lo && b.prob * 100 < hi; });
      const s = betStats(m.key, gs, MMK());
      if (!s.n) return `<td class="mut">${s.bets ? s.bets + ' pending' : '—'}</td>`;
      const stated = gs.filter(g => betResult(g, m.key, MMK()) === 'W' || betResult(g, m.key, MMK()) === 'L').reduce((a, g) => a + betOf(g, m.key, MMK()).prob, 0) / s.n * 100;
      const diff = s.pct - stated;
      return `<td class="num">${fmt(s.pct, 0)}% <span class="mut">won · said ${fmt(stated, 0)}%</span>
        <div class="calib"><span class="said" style="left:${Math.min(stated, 100)}%"></span><span class="won ${diff >= 0 ? 'ok' : 'bad'}" style="width:${Math.min(s.pct, 100)}%"></span></div>
        <div class="mut small">${s.n} graded</div></td>`;
    }).join('');
    return `<tr><td>${lo}–${hi > 100 ? '100' : hi}%</td>${cells}</tr>`;
  }).join('');
  return `<div class="panel"><h2>Does 60% really win 60%? <small>stated cover probability vs actual win rate on each model's bets</small></h2>
    <div class="table-wrap"><table><thead><tr><th>Stated</th>${MODELS.map(m => `<th style="color:${m.color}">${m.label}</th>`).join('')}</tr></thead>
    <tbody>${rows}</tbody></table></div>
    <div class="body mut small">A bar reaching the tick means the model's confidence held up. This is what decides when to switch to the Vegas rule (track-record-adjusted probability vs break-even), after about 150 graded bets per model.</div></div>`;
}

function disagreementsPanel() {
  const games = S.games.filter(g => {
    const sides = MODELS.map(m => betOf(g, m.key, MMK())).filter(Boolean).map(b => b.side);
    return new Set(sides).size > 1;
  }).sort((a, b) => b.date.localeCompare(a.date));
  const body = games.length ? games.map(g => `<tr><td class="num">${niceDate(g.date, { month: 'short', day: 'numeric' })}</td>
      <td><div class="teamcell">${logo(g.away, 'logo-sm')}${esc(shortName(g.away))} <span class="mut">${g.neutral ? 'vs' : '@'}</span> ${logo(g.home, 'logo-sm')}${esc(shortName(g.home))}</div></td>
      ${MODELS.map(m => { const b = betOf(g, m.key, MMK()); return `<td>${b ? `${esc(b.label)} ${g.final ? resChip(betResult(g, m.key, MMK())) : ''}` : '<span class="mut">no bet</span>'}</td>`; }).join('')}</tr>`).join('')
    : `<tr><td colspan="${2 + MODELS.length}" class="mut">No games yet where models bet opposite sides.</td></tr>`;
  return `<div class="panel"><h2>Model disagreements <small>games where two models bet opposite sides</small></h2>
    <div class="table-wrap"><table><thead><tr><th>Date</th><th>Matchup</th>${MODELS.map(m => `<th style="color:${m.color}">${m.label}</th>`).join('')}</tr></thead>
    <tbody>${body}</tbody></table></div></div>`;
}

function betLog() {
  const ui = S.ui.log = S.ui.log || { model: 'all', res: 'all' };
  let rows = [];
  for (const g of S.games) for (const m of MODELS) {
    const b = betOf(g, m.key, MMK());
    if (b) rows.push({ g, m, b, r: betResult(g, m.key, MMK()) });
  }
  const counts = { all: rows.length, ...Object.fromEntries(MODELS.map(m => [m.key, rows.filter(x => x.m.key === m.key).length])) };
  if (ui.model !== 'all') rows = rows.filter(x => x.m.key === ui.model);
  if (ui.res === 'W' || ui.res === 'L') rows = rows.filter(x => x.r === ui.res);
  if (ui.res === 'pending') rows = rows.filter(x => !x.r);
  rows.sort((a, b) => b.g.date.localeCompare(a.g.date) || (b.g.time || '').localeCompare(a.g.time || ''));
  return `<div class="panel" id="betlog"><h2>Bet log <small>${rows.length} bets</small></h2>
    <div class="body"><div class="controls" style="margin:0">
      <button class="chip ${ui.model === 'all' ? 'on' : ''}" data-lm="all">All models <span class="mut">${counts.all}</span></button>
      ${MODELS.map(m => `<button class="chip ${ui.model === m.key ? 'on' : ''}" data-lm="${m.key}">${m.label} <span class="mut">${counts[m.key]}</span></button>`).join('')}
      <span class="spacer"></span>
      ${[['all', 'Any result'], ['W', 'Wins'], ['L', 'Losses'], ['pending', 'Pending']].map(([k, l]) => `<button class="chip ${ui.res === k ? 'on' : ''}" data-lr="${k}">${l}</button>`).join('')}
    </div></div>
    <div class="table-wrap"><table><thead><tr><th>Date</th><th>Model</th><th>Matchup</th><th>Bet</th><th class="r">Prob</th><th class="r">Edge</th><th>Result</th><th class="r">Units</th></tr></thead>
    <tbody>${rows.length ? rows.map(({ g, m, b, r }) => `<tr><td class="num">${niceDate(g.date, { month: 'short', day: 'numeric' })}</td>
      <td><b style="color:${m.color}">${m.label}</b></td>
      <td><div class="teamcell">${logo(g.away, 'logo-sm')}${esc(shortName(g.away))} <span class="mut">${g.neutral ? 'vs' : '@'}</span> ${logo(g.home, 'logo-sm')}${esc(shortName(g.home))}</div></td>
      <td><b>${esc(b.label)}</b> ${retroTag(b)}</td><td class="r num">${fmt(b.prob * 100, 0)}%</td><td class="r num">${fmt(b.edge)}</td>
      <td>${resChip(r)}${g.final ? ` <span class="mut num">${g.final.away}-${g.final.home}</span>` : ''}</td>
      <td class="r num ${r === 'W' ? 'pos' : r === 'L' ? 'neg' : 'mut'}">${r ? unitsStr(betUnits(b, r)) : '—'}</td></tr>`).join('')
      : '<tr><td colspan="8" class="mut">No bets match.</td></tr>'}</tbody></table></div></div>`;
}

function renderModels() {
  const ui = S.ui.models = S.ui.models || { mk: 'ats' };
  const mk = MMK(), M = MARKETS[mk], other = mk === 'ats' ? 'ou' : 'ats';
  const be = S.meta.breakeven || 52.4;
  const stats = Object.fromEntries(MODELS.map(m => [m.key, betStats(m.key, S.games, MMK())]));
  const card = m => {
    const s = stats[m.key], delta = s.pct === null ? null : s.pct - be;
    const o = betStats(m.key, S.games, other);
    return `<div class="mcard${m.key === OFFICIAL ? ' official-model' : ''}" style="--c:${m.color}">
      <div class="t"><span>${m.label}${m.key === OFFICIAL ? ' <span class="tag official-tag">OFFICIAL</span>' : ''}</span><small>${esc(m.note)}</small></div>
      <div class="mk-label">${M.label} record</div>
      <div class="big num">${s.bets ? recStr(s) : '0-0'}</div>
      <div class="delta num ${delta === null ? 'mut' : delta >= 0 ? 'pos' : 'neg'}">${s.pct === null ? (s.bets ? 'no graded bets yet' : 'no bets yet') : `${fmt(s.pct)}% · ${sgn(delta)} vs ${be}% break-even`}</div>
      <div class="rows">
        <div><span>Units (1U per bet, −110)</span><b class="num ${s.units >= 0 ? 'pos' : 'neg'}">${unitsStr(s.units)}</b></div>
        <div><span>Return on risk</span><b class="num">${s.roi === null ? '—' : sgn(s.roi) + '%'}</b></div>
        <div><span>Bets</span><b class="num">${s.bets}${s.pending ? ` <span class="mut">(${s.pending} pending)</span>` : ''}</b></div>
        <div><span>Avg stated probability</span><b class="num">${s.avgProb === null ? '—' : fmt(s.avgProb, 0) + '%'}</b></div>
        <div><span>Live / retroactive</span><b class="num">${s.live} / ${s.retro}</b></div>
        <div class="other-mk"><span>${MARKETS[other].label} record</span><b class="num">${o.bets ? `${recStr(o)} · <span class="${o.units >= 0 ? 'pos' : 'neg'}">${unitsStr(o.units)}</span>` : 'no bets yet'}</b></div>
      </div></div>`;
  };
  const every = MODELS.map(m => ({ m, s: everyGameStats(m.key) }));
  $app.innerHTML = `
    <div class="page-head"><div><h1>Models</h1><div class="sub">Each model bets games it rates ${fmt((S.meta.bet_threshold || .6) * 100, 0)}%+ · ATS and O/U tracked separately · records count only bets · ${S.meta.season - 1}-${String(S.meta.season).slice(2)} season</div></div>
      ${marketToggle(ui)}</div>
    ${mk === 'ou' ? '<div class="notice">Totals: v3 = 75% KenPom tempo formula + 25% our box-score total (bias-corrected daily); v2 = KenPom tempo formula; Formula = KenPom formula with home court added to the home score.</div>' : ''}
    <div class="models-grid">${MODELS.map(card).join('')}</div>
    <div class="panel"><h2>${M.label} units over time <small>cumulative, bets only</small></h2><div class="body">
      <div class="legend">${MODELS.map(m => `<span><i style="background:${m.color}"></i>${m.label} <b class="num ${stats[m.key].units >= 0 ? 'pos' : 'neg'}">${unitsStr(stats[m.key].units)}</b></span>`).join('')}</div>${unitsChart(stats)}</div></div>
    ${calibrationPanel()}
    ${bucketTable('Bets by edge size', 'points between the model and the line · record, win %, +pending, units',
      [['Under 4 pts', b => b.edge < 4], ['4–6 pts', b => b.edge >= 4 && b.edge < 6], ['6–10 pts', b => b.edge >= 6 && b.edge < 10], ['10+ pts', b => b.edge >= 10]], 'Edge')}
    ${disagreementsPanel()}
    ${betLog()}
    <div class="panel"><h2>Every game, not just bets <small>for accuracy tracking; not a betting record</small></h2><div class="table-wrap"><table>
      <thead><tr><th>Model</th><th class="r">ATS lean, all games</th><th class="r">Straight-up winners</th><th class="r">Avg margin miss</th></tr></thead>
      <tbody>${every.map(({ m, s }) => `<tr><td><b style="color:${m.color}">${m.label}</b></td>
        <td class="r num">${s.w}-${s.l}${s.w + s.l ? ` <span class="mut">${fmt(s.w / (s.w + s.l) * 100)}%</span>` : ''}</td>
        <td class="r num">${s.su[1] ? `${s.su[0]}/${s.su[1]} <span class="mut">${fmt(s.su[0] / s.su[1] * 100, 0)}%</span>` : '—'}</td>
        <td class="r num">${s.mae === null ? '—' : fmt(s.mae) + ' pts'}</td></tr>`).join('')}</tbody></table></div></div>
    <div class="mut small" style="margin-bottom:8px">RETRO = a bet applied after the fact to the prediction and line stored before tip-off. Games predicted after tip-off never count as bets. Small samples swing a lot; judge after a few hundred bets.</div>`;
  document.querySelectorAll('[data-lm]').forEach(b => b.onclick = () => { S.ui.log.model = b.dataset.lm; rerenderLog(); });
  document.querySelectorAll('[data-lr]').forEach(b => b.onclick = () => { S.ui.log.res = b.dataset.lr; rerenderLog(); });
  document.querySelectorAll('[data-mk]').forEach(b => b.onclick = () => { ui.mk = b.dataset.mk; renderModels(); });
}
function rerenderLog() {
  document.getElementById('betlog').outerHTML = betLog();
  document.querySelectorAll('[data-lm]').forEach(b => b.onclick = () => { S.ui.log.model = b.dataset.lm; rerenderLog(); });
  document.querySelectorAll('[data-lr]').forEach(b => b.onclick = () => { S.ui.log.res = b.dataset.lr; rerenderLog(); });
}

/* ================= RATINGS ================= */
// Team Ratings = v3's own ratings (TrainModel.v3_team_ratings): points per 100 possessions vs an average D1 team.
const RCOLS = [
  ['rank', '#', t => t.v3 && t.v3.rank, 'r'], ['team', 'Team', null], ['conf', 'Conference', t => t.conf],
  ['net', 'Net', t => t.v3 && t.v3.net, 'r', 'em'], ['off', 'Offense', t => t.v3 && t.v3.off, 'r', 'em'],
  ['def', 'Defense', t => t.v3 && t.v3.def, 'r', 'em'], ['tempo', 'Tempo', t => t.v3 && t.v3.tempo, 'r'],
  ['games', 'Games', t => t.games, 'r'],
];
function heat(v, kind) {
  if (v === null || v === undefined || kind !== 'em') return fmt(v);
  const a = Math.min(1, Math.abs(v) / 30) * .55;
  const c = v >= 0 ? `rgba(34,197,94,${a})` : `rgba(240,82,82,${a})`;
  return `<span class="heat" style="background:${c}">${sgn(v)}</span>`;
}
function renderRatings() {
  const ui = S.ui.ratings = S.ui.ratings || { sort: 'rank', dir: 1, q: '', conf: '' };
  const cols = RCOLS;
  if (!cols.find(c => c[0] === ui.sort)) { ui.sort = 'rank'; ui.dir = 1; }
  const confs = [...new Set(Object.values(S.teams).map(t => t.conf))].sort();
  let rows = Object.values(S.teams).filter(t => (!ui.conf || t.conf === ui.conf) && (!ui.q || t.name.toLowerCase().includes(ui.q.toLowerCase())));
  const col = cols.find(c => c[0] === ui.sort);
  if (col && col[2]) rows.sort((a, b) => { const x = col[2](a), y = col[2](b); if (x === y) return 0; if (x === null || x === undefined) return 1; if (y === null || y === undefined) return -1; return (x < y ? -1 : 1) * ui.dir; });
  else rows.sort((a, b) => a.name.localeCompare(b.name) * ui.dir);
  const asOf = S.meta.v3_ratings_as_of;
  $app.innerHTML = `
    <div class="page-head"><div><h1>Team Ratings</h1><div class="sub">v3's rating of every D1 team, in points per 100 possessions against an average D1 team on a neutral court${asOf ? ' · updated ' + niceDate(asOf) : ''}</div></div></div>
    <div class="controls">
      <select class="select" id="conf"><option value="">All conferences</option>${confs.map(c => `<option ${c === ui.conf ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select>
      <input class="search" id="q" placeholder="Search teams…" value="${esc(ui.q)}">
    </div>
    <div class="panel"><div class="table-wrap"><table><thead><tr>${cols.map(c =>
      `<th class="sortable ${c[3] || ''} ${ui.sort === c[0] ? 'sorted' : ''}" data-s="${c[0]}">${c[1]}${ui.sort === c[0] ? (ui.dir > 0 ? ' ▲' : ' ▼') : ''}</th>`).join('')}</tr></thead>
      <tbody>${rows.map(t => `<tr class="link" data-id="${t.id}">${cols.map(c => c[0] === 'team'
        ? `<td><div class="teamcell">${logo({ id: t.id, name: t.name, logo: t.logo }, 'logo-sm')}${esc(t.name)}</div></td>`
        : `<td class="${c[3] || ''} num">${c[4] === 'em' ? heat(c[2](t), 'em') : (typeof c[2](t) === 'number' && !Number.isInteger(c[2](t)) ? fmt(c[2](t)) : esc(c[2](t) ?? '—'))}</td>`).join('')}</tr>`).join('')}
      </tbody></table></div></div>
    <div class="mut" style="font-size:12px">Offense = points per 100 possessions scored above the D1 average. Defense = points per 100 kept below the D1 average (higher is better).
      Net = Offense + Defense. v3 plays every team against every other team on a neutral court with full rosters and normal rest, so schedule strength is built in.
      Tempo = expected possessions per game. Games = games played this season.</div>`;
  document.querySelectorAll('[data-s]').forEach(th => th.onclick = () => {
    const k = th.dataset.s;
    if (ui.sort === k) ui.dir *= -1; else { ui.sort = k; ui.dir = ['rank', 'team', 'conf'].includes(k) ? 1 : -1; }
    renderRatings();
  });
  document.getElementById('conf').onchange = e => { ui.conf = e.target.value; renderRatings(); };
  const q = document.getElementById('q');
  q.oninput = e => { ui.q = e.target.value; const pos = e.target.selectionStart; renderRatings(); const n = document.getElementById('q'); n.focus(); n.setSelectionRange(pos, pos); };
  document.querySelectorAll('tr[data-id]').forEach(tr => tr.onclick = () => { location.hash = `#/cbb/team/${tr.dataset.id}`; });
}

/* ================= TEAM ================= */
function renderTeam(id) {
  const t = team(id);
  if (!t) { $app.innerHTML = '<div class="empty">Team not found.</div>'; return; }
  const sched = S.games.filter(g => String(g.home.id) === String(id) || String(g.away.id) === String(id)).sort((a, b) => a.date.localeCompare(b.date));
  const box = t.box || {};
  const avg = k => { const v = Object.values(S.teams).map(x => x.box && x.box[k]).filter(v => typeof v === 'number'); return v.reduce((a, b) => a + b, 0) / (v.length || 1); };
  const ff = [
    ['Shooting (eFG%)', 'o_efg', 'd_efg', true], ['Turnovers (per 100)', 'o_tov', 'd_tov', false],
    ['Off. rebounding %', 'o_orb', 'd_orb', true], ['Free throw rate', 'o_ftr', 'd_ftr', true],
  ];
  const meter = (v, a, goodHigh) => {
    if (typeof v !== 'number') return '<div class="meter"><span class="mid"></span></div>';
    const diff = (v - a) * (goodHigh ? 1 : -1), w = Math.min(50, Math.abs(diff) / a * 250);
    const left = diff >= 0 ? 50 : 50 - w;
    return `<div class="meter"><span style="left:${left}%;width:${w}%;background:${diff >= 0 ? 'var(--green)' : 'var(--red)'}"></span><span class="mid"></span></div>`;
  };
  const rows = sched.map(g => {
    const home = String(g.home.id) === String(id), opp = home ? g.away : g.home;
    const where = g.neutral ? 'N' : home ? 'vs' : '@';
    let res = `<span class="mut">${esc(etTime(g.time))}</span>`;
    if (g.final) {
      const me = home ? g.final.home : g.final.away, them = home ? g.final.away : g.final.home;
      res = `<b class="${me > them ? 'pos' : 'neg'}">${me > them ? 'W' : 'L'}</b> <span class="num">${me}-${them}</span>`;
    }
    const line = g.spread === null || g.spread === undefined ? '—' : fmtLine(home ? g.spread : -g.spread);
    const cells = MODELS.map(m => {
      const p = pick(g, m.key), r = result(g, m.key);
      if (!g[m.key]) return '<td class="mut">—</td>';
      const mine = home ? g[m.key].margin : -g[m.key].margin;
      return `<td class="num">${sgn(mine)} ${p ? `<span class="mut">(${p.home === home ? 'cover' : 'fade'})</span>` : ''} ${r ? `<span class="res ${r}">${r}</span>` : ''}</td>`;
    }).join('');
    const ot = team(opp.id);
    return `<tr><td class="num">${niceDate(g.date, { month: 'short', day: 'numeric' })}</td>
      <td><div class="teamcell"><span class="mut" style="width:20px">${where}</span>${logo(opp, 'logo-sm')}
        ${ot ? `<a href="#/cbb/team/${opp.id}">${ot.kenpom.rank ? `<span class="mut">${ot.kenpom.rank}</span> ` : ''}${esc(shortName(opp))}</a>` : esc(opp.name)}</div></td>
      <td>${res}</td><td class="r num">${line}</td>${cells}</tr>`;
  }).join('');
  $app.innerHTML = `
    <a class="back" href="#/cbb/ratings">← All teams</a>
    <div class="team-hero">${logo({ id: t.id, name: t.name, logo: t.logo }, 'logo-xl')}
      <div><h1>${esc(t.name)}</h1><div class="meta">${esc(t.conf)} · ${esc(t.record)}</div></div>
      <div class="ranks">
        <div class="rankbox"><div class="v num">#${t.kenpom.rank}</div><div class="k">KenPom</div></div>
        <div class="rankbox"><div class="v num">${box.rank ? '#' + box.rank : '—'}</div><div class="k">Box score</div></div>
        <div class="rankbox"><div class="v num">${sgn(t.kenpom.em)}</div><div class="k">KenPom EM</div></div>
        <div class="rankbox"><div class="v num">${fmt(t.kenpom.tempo)}</div><div class="k">Tempo #${t.kenpom.t_rank}</div></div>
      </div></div>
    <div class="models-grid">
      <div class="mcard" style="--c:#3b9eff"><div class="t"><span>KenPom</span><small>adjusted, per 100 poss.</small></div>
        <div class="rows"><div><span>Offense</span><b class="num">${fmt(t.kenpom.o)} (#${t.kenpom.o_rank})</b></div>
        <div><span>Defense</span><b class="num">${fmt(t.kenpom.d)} (#${t.kenpom.d_rank})</b></div>
        <div><span>Margin</span><b class="num">${sgn(t.kenpom.em)}</b></div></div></div>
      <div class="mcard" style="--c:#a78bfa"><div class="t"><span>Box score</span><small>${box.gp ? box.gp + ' games' : 'no games yet'}</small></div>
        <div class="rows"><div><span>Offense</span><b class="num">${fmt(box.o_eff)}</b></div>
        <div><span>Defense</span><b class="num">${fmt(box.d_eff)}</b></div>
        <div><span>Margin</span><b class="num">${sgn(box.em)}</b></div>
        <div><span>Roster prior</span><b class="num">${sgn(box.prior_em)}</b></div></div></div>
    </div>
    <div class="panel"><h2>Four factors <small>vs D1 average · green = better</small></h2><div class="body"><div class="ff">
      ${ff.map(([lab, o, d, goodHigh]) => `<div class="ffrow"><div class="h">${lab}</div>
        <div class="h" style="margin-top:8px"><span>Offense</span><b class="num">${fmt(box[o])}</b></div>${meter(box[o], avg(o), goodHigh)}
        <div class="h" style="margin-top:10px"><span>Defense allowed</span><b class="num">${fmt(box[d])}</b></div>${meter(box[d], avg(d), !goodHigh)}</div>`).join('')}
    </div></div></div>
    <div class="panel"><h2>Schedule &amp; model picks <small>margins from ${esc(shortName({ id: t.id, name: t.name }))}'s side</small></h2>
      <div class="table-wrap"><table><thead><tr><th>Date</th><th>Opponent</th><th>Result</th><th class="r">Line</th>${MODELS.map(m => `<th style="color:${m.color}">${m.label}</th>`).join('')}</tr></thead>
      <tbody>${rows || '<tr><td colspan="7" class="mut">No predicted games yet.</td></tr>'}</tbody></table></div></div>`;
}


/* ================= RESULTS (official picks) ================= */
function renderResults() {
  const ui = S.ui.results = S.ui.results || { mk: 'ats', per: 'season' };
  const mk = ui.mk || 'ats', mkLabel = Object.fromEntries(RMK)[mk];
  const chips = (attr, opts, on) => `<div class="seg">${opts.map(([k, lab]) => `<button class="chip ${on === k ? 'on' : ''}" ${attr}="${k}">${lab}</button>`).join('')}</div>`;

  // ---- 2. accuracy vs the line: RMSE, R², winner picked (games with both a v3 prediction and a line) ----
  const since = ui.per === 'last30' ? daysBack(30) : null;
  const pool = S.games.filter(g => g.final && g[OFFICIAL] && (!since || since.has(g.date)));
  const has = v => v !== null && v !== undefined && !Number.isNaN(v);
  const ROWS = [
    ['Margin', g => g[OFFICIAL].home - g[OFFICIAL].away, g => has(g.spread) ? -g.spread : null, g => g.final.home - g.final.away, true],
    ['Total', g => g[OFFICIAL].home + g[OFFICIAL].away, g => has(g.total_line) ? g.total_line : null, g => g.final.home + g.final.away, false],
    ['1H margin', g => has(g[OFFICIAL].h1_home) ? g[OFFICIAL].h1_home - g[OFFICIAL].h1_away : null, g => g.k1h && has(g.k1h.margin) ? g.k1h.margin : null,
      g => g.h1_final ? g.h1_final.home - g.h1_final.away : null, true],
    ['1H total', g => has(g[OFFICIAL].h1_home) ? g[OFFICIAL].h1_home + g[OFFICIAL].h1_away : null, g => g.k1h && has(g.k1h.total) ? g.k1h.total : null,
      g => g.h1_final ? g.h1_final.home + g.h1_final.away : null, false],
  ];
  const acc = ([lab, pf, lf, af, isMargin]) => {
    const xs = pool.map(g => [pf(g), lf(g), af(g)]).filter(([p, l, y]) => has(p) && has(l) && has(y));
    if (xs.length < 5) return `<tr><th>${lab}</th><td colspan="6" class="mut">not enough games yet</td></tr>`;
    const ys = xs.map(x => x[2]), mean = ys.reduce((s, v) => s + v, 0) / ys.length;
    const sst = ys.reduce((s, v) => s + (v - mean) ** 2, 0);
    const st = k => { const sse = xs.reduce((s, x) => s + (x[k] - x[2]) ** 2, 0);
      return { rmse: Math.sqrt(sse / xs.length), r2: sst ? 1 - sse / sst : null }; };
    const m = st(0), l = st(1);
    const win = k => { const d = xs.filter(x => x[2] !== 0 && x[k] !== 0); return d.length ? d.filter(x => Math.sign(x[k]) === Math.sign(x[2])).length / d.length * 100 : null; };
    const better = (a, b, low) => (low ? a <= b : a >= b) ? 'pos' : 'neg';
    return `<tr><th>${lab}</th><td class="num mut">${xs.length}</td>
      <td class="num"><b class="${better(m.rmse, l.rmse, true)}">${fmt(m.rmse, 2)}</b></td><td class="num">${fmt(l.rmse, 2)}</td>
      <td class="num"><b class="${better(m.r2, l.r2, false)}">${fmt(m.r2, 3)}</b></td><td class="num">${fmt(l.r2, 3)}</td>
      <td class="num">${isMargin ? `${fmt(win(0), 1)}% <span class="mut">vs ${fmt(win(1), 1)}%</span>` : '<span class="mut">—</span>'}</td></tr>`;
  };
  const accuracy = `<div class="panel"><h2>Accuracy vs the line <small>v3 prediction vs the market line, same games</small></h2>
    <div class="controls">${chips('data-per', [['season', 'Season'], ['last30', 'Last 30 days']], ui.per)}</div>
    <div class="table-wrap"><table class="acc-table"><thead><tr><th></th><th>Games</th><th>v3 RMSE</th><th>Line RMSE</th><th>v3 R²</th><th>Line R²</th><th>Winner picked</th></tr></thead>
    <tbody>${ROWS.map(acc).join('')}</tbody></table></div>
    <div class="body mut small">RMSE = typical miss in points (lower is better); R² = share of the game-to-game swings the prediction explains (higher is better).
      Full-game line = DraftKings / consensus; 1H line = Kalshi, then SportsGameOdds. Green = v3 at least as good as the line.</div></div>`;

  // ---- 3. calibration: stated probability vs actual win rate, for the selected market ----
  const picksOf = gs => gs.map(g => { if (mk === 'h1') { const p = h1Pick(g); return p && { g, prob: p.prob, r: p.result }; }
    const b = betOf(g, OFFICIAL, mk); return b && { g, prob: b.prob, r: betResult(g, OFFICIAL, mk) }; }).filter(Boolean);
  const allPicks = picksOf(S.games);
  const bks = mk === 'h1' ? [[55, 58], [58, 62], [62, 101]] : [[60, 65], [65, 70], [70, 80], [80, 101]];
  const calRows = bks.map(([lo, hi]) => {
    const ps = allPicks.filter(p => p.prob * 100 >= lo && p.prob * 100 < hi && (p.r === 'W' || p.r === 'L'));
    const lab = `${lo}–${hi > 100 ? 100 : hi}%`;
    if (!ps.length) return `<tr><td>${lab}</td><td class="mut">—</td></tr>`;
    const won = ps.filter(p => p.r === 'W').length / ps.length * 100, said = ps.reduce((s, p) => s + p.prob, 0) / ps.length * 100;
    return `<tr><td>${lab}</td><td class="num">${fmt(won, 0)}% <span class="mut">won · said ${fmt(said, 0)}% · ${ps.length} graded</span>
      <div class="calib"><span class="said" style="left:${Math.min(said, 100)}%"></span><span class="won ${won >= said ? 'ok' : 'bad'}" style="width:${Math.min(won, 100)}%"></span></div></td></tr>`;
  }).join('');
  const calibration = `<div class="panel"><h2>Does ${mk === 'h1' ? '55' : '60'}% really win ${mk === 'h1' ? '55' : '60'}%? <small>${mkLabel} picks: stated probability vs actual win rate</small></h2>
    <div class="table-wrap"><table><thead><tr><th>Stated</th><th>Result</th></tr></thead><tbody>${calRows}</tbody></table></div></div>`;

  // ---- 4. units chart: cumulative units, one line per market ----
  const COL = { ats: '#7be08f', ou: '#f2c84b', h1: '#7cc4ff' };
  const daily = Object.fromEntries(RMK.map(([k]) => [k, mkStats(k, S.games).daily]));
  const dates = [...new Set(Object.values(daily).flatMap(d => Object.keys(d)))].sort();
  let chart = '<div class="empty">The chart appears once there are two graded days.</div>';
  if (dates.length >= 2) {
    const series = RMK.map(([k, lab]) => { let c = 0; return { k, lab, pts: dates.map(d => (c += daily[k][d] || 0)) }; });
    const all = series.flatMap(s => s.pts).concat([0]);
    const lo = Math.floor(Math.min(...all) - 1), hi = Math.ceil(Math.max(...all) + 1);
    const W = 1000, H = 240, P = { l: 48, r: 16, t: 14, b: 28 };
    const x = i => P.l + i / (dates.length - 1) * (W - P.l - P.r), y = v => P.t + (hi - v) / (hi - lo) * (H - P.t - P.b);
    const ticks = [...new Set([lo, Math.round((lo + hi) / 2), hi])];
    chart = `<svg class="chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Cumulative units by market">
      ${ticks.map(v => `<line x1="${P.l}" x2="${W - P.r}" y1="${y(v)}" y2="${y(v)}" stroke="#1f2b38"/><text x="${P.l - 8}" y="${y(v) + 4}" fill="#8a9aa9" font-size="12" text-anchor="end">${v > 0 ? '+' : ''}${v}u</text>`).join('')}
      <line x1="${P.l}" x2="${W - P.r}" y1="${y(0)}" y2="${y(0)}" stroke="#3a4b5c" stroke-dasharray="4 4"/>
      ${series.map(s => `<polyline fill="none" stroke="${COL[s.k]}" stroke-width="2.5" stroke-linejoin="round" points="${s.pts.map((v, i) => x(i).toFixed(1) + ',' + y(v).toFixed(1)).join(' ')}"/>`).join('')}
      ${[...new Set([0, Math.floor((dates.length - 1) / 2), dates.length - 1])].map(i => `<text x="${x(i)}" y="${H - 8}" fill="#8a9aa9" font-size="12" text-anchor="middle">${niceDate(dates[i], { month: 'short', day: 'numeric' })}</text>`).join('')}
    </svg><div class="legend">${series.map(s => `<span><i style="background:${COL[s.k]}"></i>${s.lab} ${unitsStr(s.pts[s.pts.length - 1])}</span>`).join('')}</div>`;
  }
  const unitsPanel = `<div class="panel"><h2>Units over the season <small>official picks, 1 unit each at −110</small></h2>${chart}</div>`;

  // ---- 5. graded picks by date for the selected market ----
  const pickDates = [...new Set(allPicks.map(p => p.g.date))].sort().reverse();
  const gradedDates = [...new Set(allPicks.filter(p => p.r).map(p => p.g.date))].sort().reverse();
  if (!pickDates.includes(ui.date)) ui.date = gradedDates[0] || pickDates[0];      // default: latest day with graded picks
  const dayPicks = picksOf(S.games.filter(g => g.date === ui.date)).sort((a, b) => (a.g.time || '').localeCompare(b.g.time || ''));
  const row = ({ g, r }) => {
    let label, fin;
    if (mk === 'h1') { const p = h1Pick(g); label = `1H ${p.over ? 'OVER' : 'UNDER'} ${fmt(p.line, 1)}`;
      fin = g.h1_final ? `${esc(shortName(g.away))} ${g.h1_final.away}, ${esc(shortName(g.home))} ${g.h1_final.home} · 1H total ${g.h1_final.home + g.h1_final.away}` : null; }
    else { const b = betOf(g, OFFICIAL, mk); label = esc(b.label) + ' ' + retroTag(b);
      fin = g.final ? `${esc(shortName(g.away))} ${g.final.away}, ${esc(shortName(g.home))} ${g.final.home}${mk === 'ou' ? ` · total ${g.final.home + g.final.away}` : ''}` : null; }
    fin = fin || `${esc(shortName(g.away))} ${g.neutral ? 'vs' : '@'} ${esc(shortName(g.home))} · ${esc(etTime(g.time))}`;
    return `<div class="result-row ${r || 'pend'}"><div class="rr-main"><div class="rr-pick">${label}</div><div class="rr-final num">${fin}</div></div>
      <div class="rr-res">${resChip(r)}</div></div>`;
  };
  const dayStat = mkStats(mk, S.games.filter(g => g.date === ui.date));
  const list = `<div class="panel"><h2>Graded picks <small>${mkLabel} · ${ui.date ? niceDate(ui.date, { weekday: 'long', month: 'long', day: 'numeric' }) : ''}${dayStat.w + dayStat.l + dayStat.p ? ` · ${recStr(dayStat)} · ${unitsStr(dayStat.units)}` : ''}</small></h2>
    ${pickDates.length ? `<div class="controls"><select class="select" id="rdate">${pickDates.map(d => `<option value="${d}" ${d === ui.date ? 'selected' : ''}>${niceDate(d)}</option>`).join('')}</select></div>
      <div class="result-list">${dayPicks.map(row).join('')}</div>` : `<div class="empty">No ${mkLabel} picks yet.</div>`}</div>`;

  $app.innerHTML = `
    <div class="page-head"><div><h1>Results</h1><div class="sub">How v3's official picks and predictions are doing · ${S.meta.season - 1}-${String(S.meta.season).slice(2)} season</div></div>
      <div class="controls" style="margin:0">${chips('data-mk', RMK, mk)}</div></div>
    <div class="panel"><h2>Records <small>official picks, 1 unit each at −110</small></h2>${cbbRecordTable(mk)}</div>
    ${accuracy}${calibration}${unitsPanel}${list}`;
  document.querySelectorAll('[data-mk]').forEach(b => b.onclick = () => { ui.mk = b.dataset.mk; ui.date = null; renderResults(); });
  document.querySelectorAll('[data-per]').forEach(b => b.onclick = () => { ui.per = b.dataset.per; renderResults(); });
  const sel = document.getElementById('rdate'); if (sel) sel.onchange = e => { ui.date = e.target.value; renderResults(); };
}


/* ================= REDESIGN (Dec 2026): Picks sections, Home board, games of the night, ticker =================
   Picks = real bets only: CBB official picks (ATS, O/U, 1H) and NHL beta picks / props that have LOCKED.
   NHL plays that are still waiting on goalies stay on their game cards as "Watching". */
const pctS = p => Math.round(p * 100) + '%';
const cbbToday = () => S.games.filter(g => g.date === S.meta.today);
const sideOf = (g, s) => g[s] || {};
const byStart = (x, y) => (x.start || '').localeCompare(y.start || '') || y.w - x.w;   // picks lists: start time, then best value
function cbbPlays(mk, day = S.meta.today) {
  return S.games.filter(g => g.date === day).map(liveGame).map(g => {   // liveGame: today's live scores grade picks as games finish
    const go = { hash: mk === 'h1' ? '#/cbb/h1' : '#/cbb/picks', id: cardId(g) };
    const game = `${shortName(g.away)} @ ${shortName(g.home)}`, time = etTime(g.time).replace(' ET', '');
    if (mk === 'h1') {
      const p = h1Pick(g); if (!p) return null;
      return { start: g.time, go, logo: g.home.logo, pick: `${p.over ? 'Over' : 'Under'} ${fmt(p.line)} · 1H`, price: -110, game, time, showGame: true,
        note: `${p.src} line · ${fmt(p.edge)} pts`, edge: pctS(shownProb(p.prob, 'h1')), small: 'model', status: p.result || 'pick', w: p.prob };
    }
    const b = betOf(g, OFFICIAL, mk); if (!b) return null;
    const r = betResult(g, OFFICIAL, mk), t = mk === 'ats' ? sideOf(g, b.side) : g.home;
    return { start: g.time, go, logo: t.logo, pick: b.label.replace(t.name || '§', shortName(t)), price: -110, game, time,
      note: `edge ${fmt(b.edge)}${mk === 'ou' ? ' pts' : ''}`, edge: pctS(shownProb(b.prob, mk)), small: mk === 'ats' ? 'to cover' : 'model', status: r || 'pick', w: b.prob };
  }).filter(Boolean).sort(byStart);
}
function nhlPlaysLocked(day = nhlDay()) {
  if (!S.nhl) return [];
  return S.nhl.games.filter(g => g.date === day).flatMap(g => (g.picks || []).map(p => {
    const t = p.side === 'home' ? g.home : p.side === 'away' ? g.away : g.home;
    return { start: g.time, go: { hash: '#/nhl', id: `nhl-${g.id}` }, logo: t.logo, color: NHL_COLORS[t.abbr], pick: p.label, price: p.price, game: `${g.away.abbr} @ ${g.home.abbr}`,
      time: nhlTime(g.time).replace(' ET', ''), note: (NHL_MKT[p.market] || p.market).toLowerCase(), edge: sgn(p.ev * 100) + '%', small: 'value', status: p.result || 'locked', w: p.ev };
  })).sort(byStart);
}
function propPlays() {   // shots, points and saves props locked today, one list by start time; Top = the 5 best values
  const day = nhlDay(), out = [];
  const gm = (S.nhl ? S.nhl.games : []).filter(g => g.date === day), gt = p => (gm.find(g => g.away.abbr === p.away_abbrev && g.home.abbr === p.home_abbrev) || {}).time;
  for (const mk of ['sog', 'pts', 'sv']) {
    const P = nhlProps(mk); if (!P) continue;
    const gid = {};
    (P.slate || []).forEach(r => { gid[r.player + '|' + r.team] = r.game_id; });
    (P.history || []).filter(p => p.game_date === day).forEach(p => out.push({
      start: gt(p), go: { hash: '#/nhl/props', mkt: mk, id: propId(mk, gid[p.player + '|' + p.team], p.player, p) }, logo: (P.logos || {})[p.team], color: NHL_COLORS[p.team],
      pick: `${p.player} ${propBet(p, p.side, mk)}`, price: p.price, game: `${p.away_abbrev} @ ${p.home_abbrev}`, time: gt(p) ? nhlTime(gt(p)).replace(' ET', '') : '',
      note: `${PROP_MK[mk].note} · proj ${fmt(p.exp ?? p.exp_sog)}`, edge: sgn(p.ev * 100) + '%', small: 'value', status: p.result === 'V' ? 'P' : p.result || 'locked', w: p.ev }));
  }
  const top = new Set(out.slice().sort((x, y) => y.w - x.w).slice(0, 5));   // most people play the top 3-5
  return out.map(p => ({ ...p, top: top.has(p) })).sort(byStart);
}
const ST_LABEL = { pick: 'Pick', locked: 'Locked', W: 'Won', L: 'Lost', P: 'Push' };
const playCard = (p, i) => `<div class="bb" data-play="${i}" style="--c:${esc(p.color || '#ff9f3a')}">${p.logo ? `<img src="${esc(p.logo)}" alt="">` : '<span></span>'}
  <div style="min-width:0"><div class="t">${esc(p.pick)}</div><div class="s"><b>${odds(p.price)}</b> · ${esc(p.game)}${p.time ? ' · ' + esc(p.time) : ''} · ${esc(p.note)}</div></div>
  <div class="r"><div class="e">${esc(p.edge)}<small>${esc(p.small)}</small></div><span class="st ${p.status}">${ST_LABEL[p.status] || p.status}</span></div></div>`;
const miniCard = (p, i) => `<button type="button" class="mrow" data-play="${i}" style="--c:${esc(p.color || '#ff9f3a')}">${p.logo ? `<img src="${esc(p.logo)}" alt="">` : '<span></span>'}
  ${p.top ? '<span class="tp5">Top</span>' : ''}<span class="mp">${p.showGame ? `${esc(p.game)}<small class="mg">${esc(p.pick)}${p.time ? ' · ' + esc(p.time) : ''}</small>` : `${esc(p.pick)}${p.showTime && p.time ? `<small class="mg">${esc(p.time)}</small>` : ''}`}</span><span class="mo">${odds(p.price)}</span><span class="me ${p.status}">${p.status === 'W' || p.status === 'L' || p.status === 'P' ? ST_LABEL[p.status] : esc(p.edge)}</span></button>`;
let PLAYS = [];
function picksGroups(sport, sub) {
  const G = [];
  const add = (sp, title, plays, empty) => { if (plays.length || empty) G.push({ sp, title, plays, empty }); };
  const dP = sport === 'cbb' && S.ui.picks ? S.ui.picks.date : S.meta.today, dH = sport === 'cbb' && S.ui.h1 ? S.ui.h1.date : S.meta.today;
  const dN = nhlDay();   // NHL page shows today only
  if (sport === 'home' || (sport === 'cbb' && sub === 'picks')) { const t = p => ({ ...p, showTime: sport === 'cbb' });   // Games tab rows show the start time, like 1H
    add('Hoops', 'Spread', cbbPlays('ats', dP).map(t)); add('Hoops', 'Totals', cbbPlays('ou', dP).map(t)); }
  if (sport === 'home' || (sport === 'cbb' && sub === 'h1')) add('Hoops', '1H', cbbPlays('h1', dH));
  if (sport === 'home' || (sport === 'nhl' && sub === 'games')) {
    const n = nhlToday().filter(g => !(g.picks || []).length).reduce((k, g) => k + nhlWatch(g).length, 0);
    add('NHL', 'Game lines', nhlPlaysLocked(dN), S.off.nhl ? '' : `No NHL bets locked yet${n ? ` · ${n} watching on the game cards (waiting on goalies)` : ''}. <a href="#/nhl">NHL games ›</a>`);
  }
  if (sport === 'home' || (sport === 'nhl' && sub === 'props')) add('NHL', 'Props', propPlays());
  return G;
}
function injectPicks(sport, sub) {
  S.ui.picksAt = [sport, sub];
  const old = document.getElementById('psec'); if (old) old.remove();
  const G = picksGroups(sport, sub);
  if (!G.length) return;
  const key = sport + '/' + sub, ui = S.ui.picksOpen = S.ui.picksOpen || {}, open = ui[key] === true;   // every page: collapsed until tapped
  PLAYS = [];
  const sum0 = G.map(g => `${g.sp === 'Hoops' && sport === 'home' ? 'Hoops ' : g.sp === 'NHL' && sport === 'home' ? 'NHL ' : ''}${g.title === '1H' ? '1H' : g.title.toLowerCase()} <b>${g.plays.length}</b>`).join(' · ');
  const body = !open ? '' : G.map(g => {
    const compact = true, per = 4;
    const cards = g.plays.map(p => { PLAYS.push(p); return (compact ? miniCard : playCard)(p, PLAYS.length - 1); }).join('');
    const rows = Math.min(per, Math.max(1, g.plays.length));
    const stack = g.title === '1H';   // 1H rows name the game, so they run full width, one under another
    const byTime = sport === 'nhl' && g.title === 'Game lines';   // NHL page: picks grouped by start time
    const timed = () => { let html = '', last = null, i0 = PLAYS.length - g.plays.length;
      const home = p => (p.game || '').split('@').pop().trim();   // start time, then home team, then best pick first
      let lastGame = null;
      g.plays.map((p, i) => [p, i0 + i]).sort((a, b) => (a[0].start || '').localeCompare(b[0].start || '') || home(a[0]).localeCompare(home(b[0])) || b[0].w - a[0].w).forEach(([p, i]) => {
        if (p.start !== last) { html += `${last === null ? '' : '</div>'}<div class="ptime">${esc(nhlTime(p.start))}</div><div class="pstack">`; last = p.start; lastGame = null; }
        if (p.game !== lastGame) { html += `<div class="pgame">${esc(p.game)}</div>`; lastGame = p.game; }
        html += miniCard(p, i); });
      return html + (last === null ? '' : '</div>'); };
    const list = !g.plays.length ? `<div class="bb empty-play">${g.empty}</div>`
      : byTime ? timed()
      : stack ? `<div class="pstack">${cards}</div>`
      : `<div class="swipe ${compact ? 'mini' : ''}" style="grid-template-rows:repeat(${rows}, auto)">${cards}</div>`;
    if (sport === 'home') {   // Home: each sport / market is its own collapsible bar
      const gk = key + '|' + g.sp + g.title, go = !!(S.ui.groupOpen = S.ui.groupOpen || {})[gk], b = g.plays.reduce((m, p) => !m || p.w > m.w ? p : m, null);   // bar shows the best value
      return `<div class="pgroup"><button type="button" class="pgbar" data-gk="${esc(gk)}" aria-expanded="${go}">
          <span class="pgt"><span>${g.sp} ·</span> ${g.title}</span><span class="n">${g.plays.length}</span>
          <span class="pgb">${b ? `${esc(b.pick)} <em>${esc(b.edge)}</em>` : 'none locked yet'}</span><span class="pgc">${go ? '▴' : '▾'}</span></button>
        ${go ? `<div class="pgbody">${list}</div>` : ''}</div>`;
    }
    return `<div class="pgroup"><div class="pgh"><h3><span>${g.sp} ·</span> ${g.title}</h3><span class="n">${g.plays.length}</span>${g.plays.length > per && !stack && !byTime ? '<span class="sw">swipe ›</span>' : ''}</div>
      ${list}</div>`;
  }).join('');
  const tiles = true ? '' : `<div class="ptiles">${G.map(g => { const b = g.plays[0];
      return `<button type="button" class="ptile" style="--c:${esc((b && b.color) || '#ff9f3a')}">${b && b.logo ? `<img src="${esc(b.logo)}" alt="">` : '<span></span>'}
        <div style="min-width:0"><div class="k">${g.sp} · ${g.title}</div><div class="v">${b ? esc(b.pick) : 'none locked yet'}</div></div>
        <div class="n">${g.plays.length}<small>${b ? esc(b.edge) : ''}</small></div></button>`; }).join('')}</div>`;
  const html = `<div class="psec compact" id="psec"><button type="button" class="ph2" id="ptog" aria-expanded="${open}"><h2>Picks</h2><span class="sum">${sport === 'home' ? '' : G.map(g => `<span class="pc">${g.title}<b>${g.plays.length}</b></span>`).join('')}</span><span class="car">${open ? 'Close ▴' : 'Open ▾'}</span></button>${tiles}${body}</div>`;
  const head = $app.querySelector('.page-head');
  if (head) head.insertAdjacentHTML('afterend', html); else $app.insertAdjacentHTML('afterbegin', html);
  const tg = document.getElementById('ptog'); if (tg) tg.onclick = () => { ui[key] = !open; injectPicks(sport, sub); };
  $app.querySelectorAll('[data-gk]').forEach(el => el.onclick = () => { const k = el.dataset.gk; S.ui.groupOpen[k] = !S.ui.groupOpen[k]; injectPicks(sport, sub); });
  $app.querySelectorAll('.ptile').forEach(el => el.onclick = () => { ui[key] = true; injectPicks(sport, sub); });
  $app.querySelectorAll('[data-play]').forEach(el => el.onclick = () => goTo(PLAYS[+el.dataset.play].go));
}
function goTo(go) {
  S.ui.scrollTo = go.id;
  if (go.mkt) S.ui.nhlProps = { ...(S.ui.nhlProps || { view: 'value' }), grp: go.mkt === 'sv' ? 'gk' : 'sk', ...(go.mkt === 'sv' ? {} : { mkt: go.mkt }) };   // props: open the right tab
  if (location.hash === go.hash) route(); else location.hash = go.hash;
}
// Game of the night: the most intriguing game = both teams good x close game (CBB: our v3 ranks; NHL: power ranks)
function gameOfNight() {
  const T = S.teams, n = Object.keys(T).length || 365, C = [];
  for (const g of cbbToday()) {
    const v = g[OFFICIAL], h = team(g.home.id), a = team(g.away.id);
    if (!v || !has(v.win_prob) || !h || !a || !h.v3 || !a.v3 || g.final) continue;
    C.push({ s: (1 - ((h.v3.rank + a.v3.rank) / 2 - 1) / (n - 1)) * (1 - Math.abs(v.win_prob - .5) * 2), sport: 'cbb', g, ra: a.v3.rank, rh: h.v3.rank });
  }
  const pw = (S.nhl && S.nhl.power) || [], rank = {};
  pw.slice().sort((x, y) => y.rating - x.rating).forEach((t, i) => { rank[t.abbr] = i + 1; });
  for (const g of S.nhl ? nhlToday() : []) {
    const ra = rank[g.away.abbr] || 16, rh = rank[g.home.abbr] || 16;
    C.push({ s: (1 - ((ra + rh) / 2 - 1) / 31) * (1 - Math.abs(g.p_home - .5) * 2), sport: 'nhl', g, ra, rh });
  }
  return C.sort((x, y) => y.s - x.s);
}
const ink = c => { const x = parseInt(String(c).slice(1), 16), l = (.2126 * (x >> 16) + .7152 * (x >> 8 & 255) + .0722 * (x & 255)) / 255; return l > .55 ? '#0b0d24' : '#fff'; };
function gotnHTML() {
  const all = gameOfNight(), picks = ['cbb', 'nhl'].map(sp => all.find(c => c.sport === sp)).filter(Boolean);
  S.ui.gotn = [];
  return picks.map((c, i) => gotnCard(c, i)).join('');
}
function gotnCard(best, i) {
  const { g, sport, ra, rh } = best;
  let a, h, pa, why, line, go;
  if (sport === 'cbb') {
    const v = g[OFFICIAL];
    a = { n: shortName(g.away), logo: g.away.logo, sub: `#${ra} · ${g.away.record || ''}`, pred: v.away, color: '#ff9f3a' };
    h = { n: shortName(g.home), logo: g.home.logo, sub: `#${rh} · ${g.home.record || ''}`, pred: v.home, color: '#5cc8ff' };
    pa = 1 - v.win_prob; why = `#${ra} vs #${rh} in our ratings · projected within ${Math.max(1, Math.round(Math.abs(v.margin)))}`;
    line = `${shortName(g.home)} ${fmtLine(g.spread)}${has(g.total_line) ? ' · O/U ' + g.total_line : ''}`; go = { hash: '#/cbb/picks', id: cardId(g) };
  } else {
    a = { n: nick(g.away.name), logo: g.away.logo, sub: `power #${ra}`, pred: g.away.pred, color: NHL_COLORS[g.away.abbr] };
    h = { n: nick(g.home.name), logo: g.home.logo, sub: `power #${rh}`, pred: g.home.pred, color: NHL_COLORS[g.home.abbr] };
    pa = 1 - g.p_home; why = `power #${ra} vs #${rh} · ${pctS(Math.max(pa, 1 - pa))}–${pctS(Math.min(pa, 1 - pa))} game`;
    line = `${g.away.abbr} ${odds(g.away.ml)} · O/U ${g.total}`; go = { hash: '#/nhl', id: `nhl-${g.id}` };
  }
  S.ui.gotn[i] = go;
  const d = sport === 'cbb' ? 0 : 1, tm2 = s => `<div class="tm">${s.logo ? `<img src="${esc(s.logo)}" alt="">` : ''}<b>${esc(s.n)}</b><span>${esc(s.sub)}</span></div>`;
  return `<div class="gotn"><div class="lbl">Game of the night · ${sport === 'cbb' ? 'College hoops' : 'NHL'}</div>
    <div class="fcard" data-gotn="${i}" style="--ca:${esc(a.color)};--ch:${esc(h.color)}"><div class="hd"><span>${esc(a.n)} @ ${esc(h.n)}</span><span>${esc(etTime(g.time))}</span></div>
      <div class="mid">${tm2(a)}<div class="sc"><span class="${a.pred > h.pred ? 'w' : ''}">${fmt(a.pred, d)}</span><i>–</i><span class="${h.pred >= a.pred ? 'w' : ''}">${fmt(h.pred, d)}</span><small>our projection</small></div>${tm2(h)}</div>
      <div class="wpb"><span style="background:${esc(a.color)};width:${pa * 100}%;color:${ink(a.color)}">${esc(a.n)} ${pctS(pa)}</span><span style="background:${esc(h.color)};flex:1;text-align:right;color:${ink(h.color)}">${pctS(1 - pa)} ${esc(h.n)}</span></div>
      <div class="why"><span><b>Why:</b> ${esc(why)}</span><span>${esc(line)} · tap for the game ›</span></div></div></div>`;
}
function renderHome() {
  const nh = S.nhl ? nhlToday().length : 0, nc = cbbToday().length;
  const offTxt = sp => !S.off[sp] ? '' : S.off[sp] === 'No games today' ? 'no games' : 'not posted yet';
  $app.innerHTML = `<div class="page-head"><div><h1>Tonight's <em>board</em></h1>
      <div class="sub">${niceDate(S.meta.today, { weekday: 'long', month: 'long', day: 'numeric' })} · Hoops ${offTxt('cbb') || nc + ' games'} · NHL ${offTxt('nhl') || nh + ' games'}</div></div></div>
    ${S.off.cbb && S.off.nhl ? `<div class="empty">${S.off.cbb === S.off.nhl ? S.off.cbb : "Today's games aren't posted yet"}.</div>` : ''}
    <div id="gotn-slot"></div>`;
  // injectPicks (called by the router) puts Picks right under the title; the game of the night goes after it
  setTimeout(() => { const slot = document.getElementById('gotn-slot'); if (!slot) return; slot.innerHTML = gotnHTML();
    slot.querySelectorAll('[data-gotn]').forEach(fc => fc.onclick = () => goTo(S.ui.gotn[+fc.dataset.gotn])); }, 0);
}
function renderTicker() {
  const el = document.getElementById('ticker'); if (!el) return;
  const nh = S.nhl ? nhlToday().slice().sort((x, y) => (x.time || '').localeCompare(y.time || '')) : [];
  const cb = cbbToday().slice().sort((x, y) => (x.time || '').localeCompare(y.time || ''));
  const seg = (lab, xs) => xs.length ? `<u>${lab}</u> ` + xs.join(' <i>|</i> ') : '';
  const nhl = nh.map(g => `${esc(g.away.abbr)} @ ${esc(g.home.abbr)} <b>${odds(g.away.ml)}/${odds(g.home.ml)} O/U ${fmt(g.total)}</b>`);
  const cbb = cb.map(g => `${esc(shortName(g.away))} @ ${esc(shortName(g.home))} <b>${has(g.spread) ? esc(shortName(g.home)) + ' ' + fmtLine(g.spread) : 'no line'}${has(g.total_line) ? ' O/U ' + g.total_line : ''}</b>`);
  const all = [seg('NHL', nhl), seg('CBB', cbb)].filter(Boolean).join(' <i>|</i> ');
  if (!all) return;
  el.innerHTML = `<div>${all} <i>|</i> ${all}</div>`;
  requestAnimationFrame(() => { const d = el.firstElementChild; d.style.animationDuration = Math.max(30, Math.round(d.scrollWidth / 45)) + 's'; });
}

// pages redraw themselves on date / filter changes; keep their Picks section in step
for (const [name, sp, sub] of [['renderPicks', 'cbb', 'picks'], ['renderH1', 'cbb', 'h1'], ['renderNHL', 'nhl', 'games'], ['renderNHLProps', 'nhl', 'props']]) {
  const f = window[name]; window[name] = function (...a) { const r = f.apply(this, a); injectPicks(sp, sub); return r; };
}

// Redesign: the Today / Last 7 record box as a compact scoreboard (same data, same live refresh by id)
function recBar(kind) {
  const mks = kind === 'h1' ? [['h1', '1H O/U']] : [['ats', 'ATS'], ['ou', 'O/U']];
  const T = todayTally(kind), l7 = daysBack(7), wk = S.games.filter(g => l7.has(g.date)).map(liveGame);
  const cell = (s, pend) => {
    const has_ = s.w + s.l + s.p;
    const main = has_ ? `<b>${recStr(s)}</b><i class="${s.units >= 0 ? 'pos' : 'neg'}">${unitsStr(s.units)}</i>` : pend ? '' : '<b class="mut">—</b>';
    return `<div class="sb-v">${main}${pend ? `<em>${pend} pending</em>` : ''}</div>`;
  };
  const when = LIVE.err ? 'live scores off' : LIVE.at
    ? 'live ' + LIVE.at.toLocaleTimeString('en-US', { timeZone: 'America/New_York', hour: 'numeric', minute: '2-digit' }) : '';
  const goMk = kind === 'h1' ? 'h1' : 'ats';
  return `<div class="recbar sb" id="live-${kind}">
    <div class="sb-h"><span class="sb-t">Scoreboard</span>${when ? `<span class="sb-live">${when}</span>` : ''}
      <a class="sb-go" href="#/cbb/results" onclick="S.ui.results=Object.assign(S.ui.results||{per:'season'},{mk:'${goMk}',date:null})">Full results ›</a></div>
    <div class="sb-g"><span></span><span class="sb-k">Today</span><span class="sb-k">Last 7</span>
      ${mks.map(([mk, lab]) => `<span class="sb-m">${lab}</span>${cell(T[mk], T[mk].pend)}${cell(mkStats(mk, wk), 0)}`).join('')}</div></div>`;
}

// NHL scoreboard: Today / Last 7 / current model, by market (beta picks; props in their own board)
function nhlScoreboard(kind) {
  if (!S.nhl) return '';
  const day = nhlDay(), t0 = new Date(day + 'T12:00:00Z'), wk = new Set();
  for (let i = 1; i <= 7; i++) { const d = new Date(t0); d.setUTCDate(t0.getUTCDate() - i); wk.add(d.toISOString().slice(0, 10)); }
  const pmk = propMk(S.ui.nhlProps || {});   // props board follows the Skaters (SOG / Points) / Goalies tab
  const H = kind === 'props' ? ((nhlProps(pmk) || {}).history || []).map(p => ({ ...p, market: 'prop' })) : (S.nhl.history || []);
  const tally = ps => { const s = { w: 0, l: 0, p: 0, units: 0, pend: 0 };
    for (const p of ps) { if (!p.result) { s.pend++; continue; } if (p.result === 'V') continue;
      p.result === 'W' ? s.w++ : p.result === 'L' ? s.l++ : s.p++; s.units += p.units_won || 0; }
    return s; };
  const cell = (s, showPend) => { const n = s.w + s.l + s.p;
    return `<div class="sb-v">${n ? `<b>${s.w}-${s.l}${s.p ? '-' + s.p : ''}</b><i class="${s.units >= 0 ? 'pos' : 'neg'}">${sgn(s.units, 2)}u</i>` : showPend && s.pend ? '' : '<b class="mut">—</b>'}${showPend && s.pend ? `<em>${s.pend} pending</em>` : ''}</div>`; };
  const MK = kind === 'props' ? [['prop', PROP_MK[pmk].tab]] : [['ml', 'Moneyline'], ['total', 'Total'], ['pl', 'Puck line'], ['reg', 'Regulation']];
  if (kind === 'games') {   // NHL Games page: today only, total first, then a by-bet dropdown
    const T = H.filter(p => p.game_date === day), line = s => { const n = s.w + s.l + s.p;
      return `<div class="sb-v">${n ? `<b>${s.w}-${s.l}${s.p ? '-' + s.p : ''}</b><i class="${s.units >= 0 ? 'pos' : 'neg'}">${sgn(s.units, 2)}u</i>` : s.pend ? '' : '<b class="mut">—</b>'}${s.pend ? `<em>${s.pend} pending</em>` : ''}</div>`; };
    const parts = MK.map(([mk, lab]) => [lab, T.filter(p => p.market === mk)]).filter(([, ps]) => ps.length);
    return `<div class="recbar sb sbday"><div class="sb-h"><span class="sb-t">Scoreboard</span><span class="sb-live">${esc(niceDate(day, { weekday: 'short', month: 'short', day: 'numeric' }))}</span>
        <a class="sb-go" href="#/nhl/results">Full results ›</a></div>
      <div class="sbday-tot">${T.length ? line(tally(T)) : '<div class="sb-v"><b class="mut">' + (S.off.nhl === 'No games today' ? 'no picks today' : 'no picks yet today') + '</b></div>'}</div>
      ${parts.length ? `<details class="sbday-d"><summary>By bet ▾</summary>${parts.map(([lab, ps]) => `<div class="sbday-r"><span class="sb-m">${lab}</span>${line(tally(ps))}</div>`).join('')}</details>` : ''}</div>`;
  }
  const rows = MK.map(([mk, lab]) => { const ps = H.filter(p => p.market === mk);
    if (!ps.length && mk !== 'ml' && mk !== 'prop') return '';
    return `<span class="sb-m">${lab}</span>${cell(tally(ps.filter(p => p.game_date === day)), true)}${cell(tally(ps.filter(p => wk.has(p.game_date))))}${cell(tally(ps))}`; }).join('');
  const ver = kind === 'props' ? (nhlProps(pmk) || {}).version || 'beta' : S.nhl.model_version || 'beta';
  return `<div class="recbar sb sb4"><div class="sb-h"><span class="sb-t">Scoreboard</span><span class="sb-live">beta picks · ${esc(ver)}</span>
      <a class="sb-go" href="#/nhl/results">Full results ›</a></div>
    <div class="sb-g"><span></span><span class="sb-k">Today</span><span class="sb-k">Last 7</span><span class="sb-k">Season</span>${rows}</div></div>`;
}

/* NHL live grading (Dec 10 2026): ESPN's NHL scoreboard (+ box scores for props) grades today's beta picks and props
   in the browser as games go final, like the CBB live record. Nothing is saved: the morning NHL run still writes the
   official results. Regulation picks lose if the game went to OT / shootout; a prop player who didn't dress is void. */
const NHL_ESPN_ABBR = { NJ: 'NJD', SJ: 'SJS', TB: 'TBL', LA: 'LAK', UTAH: 'UTA', MON: 'MTL', CLS: 'CBJ' };
const NLIVE = { finals: {}, box: {}, at: null, timer: null };   // box: game -> player -> { sog, pts }
const nhlUnfinished = () => nhlOn(nhlSlate()).some(g => !NLIVE.finals[g.away.abbr + '@' + g.home.abbr]);   // final-score bars
const allPropHist = () => ['props', 'props_pts', 'props_sv'].flatMap(k => (S.nhl[k] || {}).history || []);
async function fetchNhlLive() {
  const day = S.nhl && nhlSlate(); if (!day) return;
  const sb = await fetch(`https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates=${day.replace(/-/g, '')}`, { cache: 'no-store' }).then(r => r.json());
  const P = allPropHist();
  const want = new Set(P.filter(p => p.game_date === day && !p.result).map(p => p.away_abbrev + '@' + p.home_abbrev));
  const finals = {};   // rebuilt every refresh, so a game ESPN flagged final too early goes back to pending
  for (const ev of sb.events || []) {
    const st = (ev.status || {}).type || {};
    if (!(st.state === 'post' && st.completed === true && ev.status.period >= 3)) continue;
    const t = {};
    for (const x of ev.competitions[0].competitors) t[x.homeAway] = { ab: NHL_ESPN_ABBR[x.team.abbreviation] || x.team.abbreviation, score: +x.score };
    if (t.home.score === t.away.score) continue;   // a hockey game can't end tied
    const key = t.away.ab + '@' + t.home.ab, det = st.shortDetail || '';
    finals[key] = { home: t.home.score, away: t.away.score, reg: !/OT|SO/.test(det) };
    if (want.has(key) && !NLIVE.box[key]) {
      const s = await fetch(`https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/summary?event=${ev.id}`, { cache: 'no-store' }).then(r => r.json()).catch(() => null);
      if (s && s.boxscore) {
        const m = { id: {}, nm: {} }, put = (x, v) => { m.id[String(x.athlete.id)] = v; m.nm[x.athlete.displayName] = v; };
        for (const tp of s.boxscore.players || []) for (const grp of tp.statistics || []) {
          const L = grp.labels || [], i = L.indexOf('S'), g = L.indexOf('G'), a = L.indexOf('A');   // "S" = shots on goal (checked against the NHL box score)
          if (i >= 0) for (const x of grp.athletes || []) put(x, { sog: +x.stats[i], pts: (+x.stats[g] || 0) + (+x.stats[a] || 0) });
          const v = L.indexOf('SV');   // goalies: saves; ESPN lists them in order of appearance, so the first is the starter
          if (v >= 0) (grp.athletes || []).forEach((x, k) => put(x, { sv: +x.stats[v], starter: k === 0 }));
        }
        NLIVE.box[key] = m;
      }
    }
  }
  for (const k of Object.keys(NLIVE.box)) if (!finals[k]) delete NLIVE.box[k];
  NLIVE.finals = finals;
  NLIVE.at = new Date();
}
const nhlWinU = price => price > 0 ? price / 100 : 100 / -price;
function nhlGrade(p, f) {
  if (!f) return null;
  const hm = f.home - f.away, mine = p.side === 'home' ? hm : -hm;
  if (p.market === 'ml') return mine > 0 ? 'W' : 'L';
  if (p.market === 'reg') return f.reg && mine > 0 ? 'W' : 'L';
  if (p.line == null || p.line !== p.line) return null;   // no line = can't grade (Dec 17 2026: game-card picks were sent without it)
  if (p.market === 'pl') return mine + p.line > 0 ? 'W' : 'L';
  const tot = f.home + f.away;
  return tot === p.line ? 'P' : (tot > p.line) === (p.side === 'over') ? 'W' : 'L';
}
function applyNhlLive() {
  const day = nhlSlate(), units = (p, r) => r === 'W' ? (p.units || 1) * nhlWinU(p.price) : r === 'L' ? -(p.units || 1) : 0;
  const setR = (p, r) => { if (r && !p.result) { p.result = r; p.units_won = units(p, r); p.live = true; } };
  for (const p of [...(S.nhl.history || []), ...S.nhl.games.flatMap(g => g.picks || []), ...allPropHist()])   // regrade: only results graded here, never saved ones
    if (p.live) { p.result = p.units_won = p.stat = null; p.live = false; }
  for (const p of S.nhl.history || []) if (p.game_date === day) setR(p, nhlGrade(p, NLIVE.finals[p.away_abbrev + '@' + p.home_abbrev]));
  for (const g of nhlOn(day)) for (const p of g.picks || []) setR(p, nhlGrade(p, NLIVE.finals[g.away.abbr + '@' + g.home.abbr]));
  for (const p of allPropHist()) {
    if (p.game_date !== day || p.result) continue;
    const key = p.away_abbrev + '@' + p.home_abbrev, m = NLIVE.box[key];
    if (!NLIVE.finals[key] || !m) continue;
    const b = (has(p.espn_id) && m.id[String(p.espn_id)]) || m.nm[p.player];   // ESPN id first (same as Python's player match), then name
    if (b === undefined || (p.market === 'sv' && !b.starter)) { p.result = 'V'; p.units_won = 0; p.live = true; continue; }   // didn't dress / didn't start
    const s = p.market === 'pts' ? b.pts : p.market === 'sv' ? b.sv : b.sog;
    if (s === undefined || Number.isNaN(s)) { p.result = 'V'; p.units_won = 0; p.live = true; continue; }
    p.stat = s; setR(p, (s > p.line) === (p.side === 'over') ? 'W' : 'L');
  }
}
async function refreshNhlLive() {
  try { await fetchNhlLive(); applyNhlLive(); } catch (e) { return; }
  const h = location.hash || '#/', y = window.scrollY;
  if (h === '#/' || h === '' || h.startsWith('#/nhl')) { route(); window.scrollTo(0, y); }
  const day = nhlSlate(), pend = [...(S.nhl.history || []), ...allPropHist()].some(p => p.game_date === day && !p.result) || nhlUnfinished();
  if (!pend && NLIVE.timer) { clearInterval(NLIVE.timer); NLIVE.timer = null; }
}
function startNhlLive() {
  if (!S.nhl) return;
  const day = nhlSlate(), pend = [...(S.nhl.history || []), ...allPropHist()].some(p => p.game_date === day && !p.result) || nhlUnfinished();
  if (!pend) return;
  refreshNhlLive();
  NLIVE.timer = setInterval(() => { if (!document.hidden) refreshNhlLive(); }, LIVE_EVERY_MS);
}
/* ---------------- boot ---------------- */
load().then(() => { setSportDots(); renderTicker(); route(); startLive(); startNhlLive(); }).catch(e => {
  $app.innerHTML = `<div class="empty">Could not load the data files (${esc(e.message)}).<br>
    Run <code>python BuildSite.py</code>, then serve the folder: <code>python -m http.server -d site 8000</code>.</div>`;
});
