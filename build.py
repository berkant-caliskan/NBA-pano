import pandas as pd, numpy as np, json, math, datetime as dt, sys
from collections import defaultdict
import os, subprocess, re, unicodedata

D = '/tmp/nbadata/'
os.makedirs(D, exist_ok=True)

def get(url, name):
    subprocess.run(['curl', '-sSfL', '-m', '200', '-o', D + name, url], check=True)

SD = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/'
IF = 'https://raw.githubusercontent.com/skilzzzzz123-netizen/nba-injury-feed/main/'

for tag, f in [
    ('espn_nba_player_boxscores', 'player_box_2027.csv'),
    ('espn_nba_player_boxscores', 'player_box_2026.csv'),
    ('espn_nba_team_boxscores', 'team_box_2027.csv'),
    ('espn_nba_schedules', 'nba_schedule_2027.csv'),
]:
    get(SD + tag + '/' + f, f)

get(IF + 'attempts.csv', 'attempts.csv')
try:
    get(IF + 'props/snapshots.csv', 'props.csv')
except Exception:
    open(D + 'props.csv', 'w').write('state,over_line,under_line,over_odds,under_odds,fetched_utc,fetched_et,player,market,over_book,under_book\n')

def norm(x):
    return re.sub(r'[^a-z]', '', unicodedata.normalize('NFKD', str(x)).encode('ascii', 'ignore').decode().lower())

def nm(x):
    return re.sub(r'(jr|sr|iii|ii|iv)$', '', norm(x))

def load(y):
    d = pd.read_csv(D + f'player_box_{y}.csv', low_memory=False)
    d = d[d.season_type.isin([2, 3, 5])]
    d = d[d.team_abbreviation.notna()]
    return d

p26, p27 = load(2026), load(2027)
sch = pd.read_csv(D + 'nba_schedule_2027.csv', low_memory=False)
NBA = set(sch[sch.season_type == 2].home_abbreviation) & set(sch[sch.season_type == 2].away_abbreviation)
p26 = p26[p26.team_abbreviation.isin(NBA)]
p27 = p27[p27.team_abbreviation.isin(NBA)]

KEYS = ['pts', 'reb', 'ast', 'tpm', 'stl', 'blk', 'tov']
COLS = ['points', 'rebounds', 'assists', 'three_point_field_goals_made', 'steals', 'blocks', 'turnovers']
MK = {'pts': [0], 'reb': [1], 'ast': [2], 'tpm': [3], 'pra': [0, 1, 2], 'pr': [0, 1], 'pa': [0, 2], 'ra': [1, 2], 'stl': [4], 'blk': [5], 'sb': [4, 5], 'tov': [6]}

def rows(d, season):
    out = []
    for r in d.itertuples():
        m = r.minutes
        if str(r.did_not_play).lower() == 'true' or not (m == m) or m <= 0:
            continue
        v = [getattr(r, c) for c in COLS]
        if any(x != x for x in v):
            continue
        pos = str(r.athlete_position_abbreviation)
        pos = 'G' if 'G' in pos else ('C' if pos == 'C' else 'F')
        out.append(dict(
            id=int(r.athlete_id), name=r.athlete_display_name, pos=pos,
            team=r.team_abbreviation, opp=r.opponent_team_abbreviation,
            home=int(r.home_away == 'home'), date=str(r.game_date)[:10],
            min=float(m), v=np.array(v, float), gid=int(r.game_id),
            season=season, start=str(r.starter).lower() == 'true'
        ))
    return sorted(out, key=lambda x: x['date'])

R26, R27 = rows(p26, 26), rows(p27, 27)

def day(s):
    return dt.date.fromisoformat(s)

def effects(R):
    by = defaultdict(list)
    for r in R:
        by[r['id']].append(r)
    agg = defaultdict(lambda: [0, 0])
    for L in by.values():
        if len(L) < 20:
            continue
        tot = sum(x['v'] for x in L)
        mins = sum(x['min'] for x in L)
        prev = None
        for x in L:
            exp = tot / mins * x['min']
            keys = ['H' if x['home'] else 'A']
            if prev and (day(x['date']) - day(prev)).days == 1:
                keys.append('B')
            prev = x['date']
            for k in keys:
                agg[k][0] = agg[k][0] + x['v']
                agg[k][1] = agg[k][1] + exp
    return {k: np.clip(a / b, 0.9, 1.1) for k, (a, b) in agg.items()}

EFF = effects(R26)
prior = {}
tmp = defaultdict(lambda: [0, 0, 0])
posr = defaultdict(lambda: [0, 0])
for r in R26:
    t = tmp[r['id']]
    t[0] = t[0] + r['v']
    t[1] += r['min']
    t[2] += 1
    posr[r['pos']][0] = posr[r['pos']][0] + r['v']
    posr[r['pos']][1] += r['min']
for i, (a, m, n) in tmp.items():
    if m >= 200:
        prior[i] = a / m
POS = {k: a / m for k, (a, m) in posr.items()}
h2h = defaultdict(list)
for r in R26:
    h2h[(r['id'], r['opp'])].append(r)

class State:
    def __init__(s):
        s.pl = defaultdict(list)
        s.allow = defaultdict(lambda: [np.zeros(7), set()])
        s.lg = [np.zeros(7), set()]
        s.apos = defaultdict(lambda: [np.zeros(7), 0.0])
        s.lpos = defaultdict(lambda: [np.zeros(7), 0.0])

    def add(s, r):
        s.pl[r['id']].append(r)
        a = s.allow[r['opp']]
        a[0] += r['v']
        a[1].add(r['gid'])
        s.lg[0] += r['v']
        s.lg[1].add((r['gid'], r['team']))
        for d, k in ((s.apos, (r['opp'], r['pos'])), (s.lpos, r['pos'])):
            d[k][0] += r['v']
            d[k][1] += r['min']

    def oppf(s, opp, pos):
        a, g = s.allow.get(opp, (None, set()))
        n = len(g)
        if not n or not s.lg[1]:
            return np.ones(7)
        lg = s.lg[0] / len(s.lg[1])
        team = (a / n) / np.maximum(lg, 1e-9)
        x, m = s.apos.get((opp, pos), (np.zeros(7), 0))
        y, m2 = s.lpos[pos]
        pf = (x / m) / np.maximum(y / m2, 1e-9) if m > 0 else np.ones(7)
        f = 0.6 * team + 0.4 * pf
        return np.clip(1 + (f - 1) * (n / (n + 12)) * 0.7, 0.85, 1.15)

    def predict(s, pid, pos, opp, home, date, prev=None):
        L = s.pl[pid]
        if len(L) < 5:
            return None
        mins = [x['min'] for x in L]
        em = 0.45 * np.mean(mins[-5:]) + 0.3 * np.mean(mins[-10:]) + 0.25 * np.mean(mins)
        w = np.array([0.5 ** ((len(L) - 1 - i) / 12) for i in range(len(L))])
        num = sum(wi * x['v'] for wi, x in zip(w, L))
        den = float(sum(wi * x['min'] for wi, x in zip(w, L)))
        base = prior.get(pid, POS[pos])
        K = 250 if pid in prior else 120
        rate = (num + base * K) / (den + K)
        f = s.oppf(opp, pos) * EFF['H' if home else 'A']
        b2b = (day(date) - day(prev or L[-1]['date'])).days == 1
        if b2b:
            f = f * EFF.get('B', 1)
        H = h2h.get((pid, opp), []) + [x for x in L if x['opp'] == opp]
        if H:
            hv = sum(x['v'] for x in H)
            hm = sum(x['min'] for x in H)
            ratio = (hv / hm + 0.02) / (rate + 0.02)
            n = len(H)
            f = f * np.clip(1 + (ratio - 1) * (n / (n + 6)) * 0.15, 0.92, 1.08)
        return em, em * rate * f, f

S = State()
bt = []
PRED = {}
XS = []
TG = defaultdict(list)

def regulars(t):
    last = TG[t][-10:]
    ids = set().union(*last) if last else set()
    out_ = {}
    for i in ids:
        L = S.pl[i]
        if not L or L[-1]['team'] != t or sum(i in g for g in last) < 3:
            continue
        m = float(np.mean([x['min'] for x in L[-10:]]))
        if m >= 20:
            out_[i] = m
    return out_

def xval(pid, missing):
    h = [x.get('M', 0) for x in S.pl[pid][-10:]]
    return (missing - float(np.mean(h))) / 100 if h else 0.0

dates = sorted({r['date'] for r in R27})
TODAY = dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date().isoformat()
byd = defaultdict(list)
for r in R27:
    byd[r['date']].append(r)

for d in dates:
    played_ = defaultdict(set)
    for r in byd[d]:
        played_[r['team']].add(r['id'])
    for t, ids in played_.items():
        reg = regulars(t)
        M_ = sum(m for i, m in reg.items() if i not in ids)
        for r in byd[d]:
            if r['team'] == t:
                r['M'] = M_
    for r in byd[d]:
        o = S.predict(r['id'], r['pos'], r['opp'], r['home'], d)
        if o:
            PRED[(nm(r['name']), d)] = (o[1], r['v'], xval(r['id'], r['M']), r['gid'], r['team'])
        if o and o[0] >= 15 and r['min'] >= 1:
            last = [x for x in S.pl[r['id']]]
            bt.append((d, o[1], r['v'], last))
            XS.append(xval(r['id'], r['M']))
    for r in byd[d]:
        S.add(r)
    for t, ids in played_.items():
        TG[t].append(ids)

cut = dates[int(len(dates) * 0.6)]
NK = len(KEYS)
num_ = np.zeros(NK)
den_ = np.zeros(NK)
for b, x in zip(bt, XS):
    if b[0] < cut:
        num_ += x * b[1] * (b[2] - b[1])
        den_ += (x * b[1]) ** 2
BETA = np.clip(num_ / np.maximum(den_, 1e-9), -0.6, 0.6)
BETA = BETA * np.array([1.0 if k == 'pts' else 0.0 for k in KEYS])

def adj(mu, x):
    return mu * np.clip(1 + BETA * x, 0.8, 1.3)

def mae(rs):
    return [round(float(np.mean([abs(m[i] - y[i]) for m, y in rs])), 4) for i in (0, 1, 2)]

sel = [(b, x) for b, x in zip(bt, XS) if b[0] >= cut and x >= 0.2]
MATE = [len(sel), mae([(b[1], b[2]) for b, x in sel]), mae([(adj(b[1], x), b[2]) for b, x in sel])]
bt = [(b[0], adj(b[1], x), b[2], b[3]) for b, x in zip(bt, XS)]
PRED = {k: (adj(v[0], v[2]), v[1], v[3], v[4]) for k, v in PRED.items()}

def fit_k(mu, y):
    ex = np.sum((y - mu) ** 2 - mu)
    return float(np.sum(mu ** 2) / ex) if ex > 0 else 1000.0

def cdf(mu, k, n):
    p = k / (k + mu)
    t = p ** k
    s = t
    for i in range(n):
        t *= (i + k) / (i + 1) * (1 - p)
        s += t
    return min(1.0, s)

K = {}
train = [b for b in bt if b[0] < cut]
test = [b for b in bt if b[0] >= cut]
for m, ix in MK.items():
    K[m] = fit_k(np.array([b[1][ix].sum() for b in train]), np.array([b[2][ix].sum() for b in train]))

obs = []
model_only_preds = []
for d, mu, y, _ in test:
    for m, ix in MK.items():
        a = mu[ix].sum()
        v = y[ix].sum()
        for mult in (0.6, 0.8, 1.0, 1.2, 1.4):
            line = math.floor(a * mult) + 0.5
            po = 1 - cdf(a, K[m], int(line))
            side = po >= 0.5
            p_side = po if side else 1 - po
            hit = int((v > line) == side)
            obs.append((p_side, hit, m))
            if mult == 1.0:
                model_only_preds.append((p_side, hit))

o = pd.DataFrame(obs, columns=['p', 'hit', 'm'])
o['bin'] = pd.cut(o.p, [0.5, 0.6, 0.7, 0.8, 0.9, 1.001], right=False)
cal = o.groupby('bin', observed=True).agg(pred=('p', 'mean'), real=('hit', 'mean'), n=('hit', 'size'))
CAL = [[round(float(a), 3), round(float(b), 3), int(c)] for a, b, c in cal.values]

if model_only_preds:
    mp = np.array([x[0] for x in model_only_preds])
    mh = np.array([x[1] for x in model_only_preds])
    eps = 1e-6
    mp_c = np.clip(mp, eps, 1 - eps)
    MODEL_ONLY = {
        'n': int(len(mh)),
        'winrate': round(float(mh.mean()), 3),
        'brier': round(float(np.mean((mp - mh) ** 2)), 4),
        'logloss': round(float(-np.mean(mh * np.log(mp_c) + (1 - mh) * np.log(1 - mp_c))), 4),
    }
else:
    MODEL_ONLY = {'n': 0, 'winrate': None, 'brier': None, 'logloss': None}

# ---- upcoming
TR = dt.timezone(dt.timedelta(hours=3))
up = sch[
    (sch.status_type_completed.astype(str).str.lower() != 'true')
    & (sch.game_date >= TODAY)
    & (sch.game_date <= str(day(TODAY) + dt.timedelta(9)))
    & sch.home_abbreviation.isin(NBA)
    & sch.away_abbreviation.isin(NBA)
].sort_values('date')
done = sch[(sch.status_type_completed.astype(str).str.lower() == 'true') & sch.season_type.isin([2, 3, 5]) & sch.home_abbreviation.isin(NBA)].sort_values('date')
lastgids = defaultdict(list)
for r in done.itertuples():
    for t in (r.home_abbreviation, r.away_abbreviation):
        lastgids[t].append(int(r.game_id))
cur = {i: L[-1]['team'] for i, L in S.pl.items()}
played = defaultdict(set)
for r in R27:
    played[r['id']].add(r['gid'])
tdays = defaultdict(set)
for r in sch.itertuples():
    for t in (r.home_abbreviation, r.away_abbreviation):
        tdays[t].add(str(r.game_date)[:10])

games = []
for g in up.itertuples():
    when = dt.datetime.fromisoformat(g.date.replace('Z', '+00:00')).astimezone(TR)
    gd = str(g.game_date)[:10]
    h, a = g.home_abbreviation, g.away_abbreviation
    pls = []
    for i, t in cur.items():
        if t not in (h, a):
            continue
        L = S.pl[i]
        if len(L) < 5:
            continue
        y = str(day(gd) - dt.timedelta(1))
        o_ = S.predict(i, L[-1]['pos'], a if t == h else h, t == h, gd, y if y in tdays[t] else '2000-01-01')
        if not o_ or o_[0] < 14:
            continue
        miss = 0
        for gid in reversed(lastgids[t]):
            if gid in played[i]:
                break
            miss += 1
        if miss >= 8:
            continue
        of = S.oppf(a if t == h else h, L[-1]['pos'])
        pls.append([i, t, round(float(o_[0]), 1), [round(float(x), 3) for x in o_[1]], miss, [round(float(of[k]), 3) for k in (0, 1, 2, 3)]])
    pls.sort(key=lambda x: -x[3][0])
    games.append(dict(
        id=int(g.game_id), day=when.strftime('%Y-%m-%d'), time=when.strftime('%H:%M'),
        us=gd, h=h, a=a, pl=pls,
        b2b=[int(str(day(gd) - dt.timedelta(1)) in tdays[t]) for t in (a, h)]
    ))

# ---- sportsbook lines + The Odds API fallback
PM = {
    'points': 'pts', 'rebounds': 'reb', 'assists': 'ast', '3-pointers': 'tpm',
    'points,-rebounds,-&-assists': 'pra', 'points-&-rebounds': 'pr',
    'points-&-assists': 'pa', 'rebounds-&-assists': 'ra'
}
pr = pd.read_csv(D + 'props.csv')
ODDS_STATUS = 'snapshots'
ODDS_WARNING = None

def is_props_stale(df):
    if df.empty or 'fetched_utc' not in df.columns:
        return True
    ts = pd.to_datetime(df['fetched_utc'], utc=True, errors='coerce').dropna()
    if ts.empty:
        return True
    age_hours = (dt.datetime.now(dt.timezone.utc) - ts.max().to_pydatetime()).total_seconds() / 3600.0
    return age_hours > 6.0

if is_props_stale(pr):
    api_key = os.environ.get('ODDS_API_KEY', '').strip()
    if api_key:
        try:
            events_path = D + 'odds_events.json'
            subprocess.run([
                'curl', '-sSfL', '-m', '30',
                f'https://api.the-odds-api.com/v4/sports/basketball_nba/events?apiKey={api_key}',
                '-o', events_path
            ], check=True)
            ev_list = json.load(open(events_path))
            fb_rows = []
            now_utc_str = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
            now_et_str = dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).strftime('%Y-%m-%d %H:%M:%S')
            mkt_map = {
                'player_points': 'points',
                'player_rebounds': 'rebounds',
                'player_assists': 'assists',
                'player_threes': '3-pointers',
                'player_points_rebounds_assists': 'points,-rebounds,-&-assists',
            }
            for ev in ev_list[:6]:
                eid = ev.get('id')
                if not eid:
                    continue
                op_path = D + f'odds_{eid}.json'
                rc = subprocess.run([
                    'curl', '-sSfL', '-m', '30',
                    f'https://api.the-odds-api.com/v4/sports/basketball_nba/events/{eid}/odds?apiKey={api_key}&regions=us&markets={",".join(mkt_map.keys())}&oddsFormat=american',
                    '-o', op_path
                ], capture_output=True).returncode
                if rc != 0:
                    continue
                payload = json.load(open(op_path))
                for bk in payload.get('bookmakers', []):
                    bname = bk.get('title', 'OddsAPI')
                    for mk in bk.get('markets', []):
                        m_lbl = mkt_map.get(mk.get('key'))
                        if not m_lbl:
                            continue
                        by_player = defaultdict(dict)
                        for oc in mk.get('outcomes', []):
                            pname = oc.get('description')
                            side = oc.get('name')
                            pt = oc.get('point')
                            pr_odds = oc.get('price')
                            if pname is not None and pt is not None and pr_odds is not None:
                                by_player[(pname, pt)][side] = pr_odds
                        for (pname, pt), sides in by_player.items():
                            if 'Over' in sides and 'Under' in sides:
                                fb_rows.append(dict(
                                    state='Pregame', player=pname, market=m_lbl,
                                    over_line=pt, under_line=pt,
                                    over_odds=sides['Over'], under_odds=sides['Under'],
                                    over_book=bname, under_book=bname,
                                    fetched_utc=now_utc_str, fetched_et=now_et_str
                                ))
            if fb_rows:
                pr = pd.DataFrame(fb_rows)
                ODDS_STATUS = 'odds_api_fallback'
                ODDS_WARNING = 'snapshots.csv güncel değil; The Odds API yedeği kullanıldı.'
            else:
                ODDS_STATUS = 'model_only'
                ODDS_WARNING = 'Çizgiler güncel değil (The Odds API oyuncu prop döndürmedi).'
        except Exception:
            ODDS_STATUS = 'model_only'
            ODDS_WARNING = 'Çizgiler güncel değil (The Odds API yedek isteği başarısız).'
    else:
        ODDS_STATUS = 'model_only'
        ODDS_WARNING = 'Çizgiler güncel değil (ODDS_API_KEY tanımlı değil).'

def dec(a):
    a = float(str(a).replace('+', '')) if str(a).lower() != 'even' else 100
    return 1 + (a / 100 if a > 0 else 100 / -a)

BT = {t: [0, 0, 0.0] for t in (0, 0.05, 0.10, 0.20)}
LINES = defaultdict(dict)
H = []
W = 0.2
ALT = [0.0, 0.0, 0]
MBT = []
mbt_from = None

if not pr.empty and {'state', 'over_line', 'under_line', 'over_odds', 'under_odds', 'fetched_utc', 'fetched_et', 'player', 'market'}.issubset(pr.columns):
    pr = pr[pr.state == 'Pregame'].dropna(subset=['over_line', 'under_line', 'over_odds', 'under_odds']).sort_values('fetched_utc')
    if not pr.empty:
        pr['d'] = pr.fetched_et.astype(str).str[:10]
        pr['k'] = pr.player.map(nm)
        pr['m'] = pr.market.map(PM)
        pr = pr.dropna(subset=['m']).drop_duplicates(['d', 'k', 'm'], keep='last')
        mbt_from = pr.d.min() if not pr.empty else None

        for r in pr.itertuples():
            q = PRED.get((r.k, r.d))
            if not q:
                continue
            mu, y, _, _ = q
            ix = MK[r.m]
            a_ = mu[ix].sum()
            v_ = y[ix].sum()
            cands = []
            for side, line, od in (('o', r.over_line, r.over_odds), ('u', r.under_line, r.under_odds)):
                p = 1 - cdf(a_, K[r.m], int(math.floor(line)))
                if side == 'u':
                    p = 1 - p if line % 1 else cdf(a_, K[r.m], int(line) - 1)
                if v_ == line:
                    continue
                o_ = dec(od)
                cands.append((p * o_ - 1, (v_ > line) == (side == 'o'), o_))
            if not cands:
                continue
            ev, win, o_ = max(cands)
            for t in BT:
                if ev > t:
                    BT[t][0] += 1
                    BT[t][1] += int(win)
                    BT[t][2] += (o_ - 1) if win else -1
        MBT = [[t, n, round(w / n, 3), round(pl / n, 3)] for t, (n, w, pl) in BT.items() if n]

        for r in pr[pr.d >= TODAY].itertuples():
            LINES[(r.d, r.k)][r.m] = [
                float(r.over_line), round(dec(r.over_odds), 2), r.over_book,
                float(r.under_line), round(dec(r.under_odds), 2), r.under_book
            ]

        def mkt_mu(mk, line, po):
            lo, hi = 0.01, 90.0
