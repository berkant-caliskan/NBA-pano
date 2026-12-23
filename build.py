import pandas as pd, numpy as np, json, math, datetime as dt, sys, traceback
from collections import defaultdict
import os, subprocess, re, unicodedata

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(BASE_DIR, 'data.json')
D = '/tmp/nbadata/'
os.makedirs(D, exist_ok=True)

def load_existing_json():
    if os.path.exists(OUT_JSON):
        try:
            with open(OUT_JSON, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def write_fallback_json(status, warning, err_msg=None):
    existing = load_existing_json()
    existing.setdefault('asof', dt.date.today().isoformat())
    existing.setdefault('games', [])
    existing.setdefault('teams', {})
    existing.setdefault('players', {})
    existing.setdefault('meet', [])
    existing.setdefault('K', {})
    existing.setdefault('cal', [])
    existing.setdefault('ntest', 0)
    existing.setdefault('testfrom', None)
    existing.setdefault('mbt', [])
    existing.setdefault('mate', None)
    existing.setdefault('W', 0.2)
    existing.setdefault('alt', [0.0, 0.0, 0])
    existing.setdefault('mbt_from', None)
    existing.setdefault('model_only_stats', {'n': 0, 'winrate': None, 'brier': None, 'logloss': None, 'by_market': {}})
    existing.setdefault('coupon_backtest', {
        'coupons': 0, 'winrate': None, 'roi': None, 'avg_odds': None,
        'sample_size_warning': True,
        'lined_count': 0, 'model_only_count': 0,
        'rule': 'distinct_games_2_to_3_legs_odds_2.00_2.50'
    })
    existing.setdefault('blowout_stats', {
        'n_high': 0, 'n_normal': 0, 'pts_mae_high': None, 'pts_mae_normal': None,
        'pra_mae_high': None, 'pra_mae_normal': None, 'blowout_factor': 1.0, 'blowout_adj_applied': False
    })
    existing.setdefault('clv_summary', {'n': 0, 'avg_edge': None})
    existing.setdefault('odds_remaining', None)
    existing.setdefault('report', 'Yedek mod')
    existing['odds_status'] = status
    existing['odds_warning'] = warning
    if err_msg:
        existing['build_error'] = err_msg[:500]
    existing['built'] = dt.datetime.now(dt.timezone(dt.timedelta(hours=3))).strftime('%d.%m %H:%M')
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(existing, f, separators=(',', ':'), ensure_ascii=False)

def get(url, name):
    subprocess.run(['curl', '-sSfL', '-m', '200', '-o', D + name, url], check=True)

def curl_with_headers(url, out_path, hdr_path):
    rc = subprocess.run(
        ['curl', '-sSfL', '-m', '30', '-D', hdr_path, '-o', out_path, url],
        capture_output=True
    ).returncode
    remaining = None
    if os.path.exists(hdr_path):
        try:
            with open(hdr_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if line.lower().startswith('x-requests-remaining:'):
                        val = line.split(':', 1)[1].strip()
                        if val.isdigit():
                            remaining = int(val)
        except Exception:
            pass
    return rc, remaining

def norm(x):
    return re.sub(r'[^a-z]', '', unicodedata.normalize('NFKD', str(x)).encode('ascii', 'ignore').decode().lower())

def nm(x):
    return re.sub(r'(jr|sr|iii|ii|iv)$', '', norm(x))

def main():
    prev_json = load_existing_json()
    prev_remaining = prev_json.get('odds_remaining')

    SD = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/'
    IF = 'https://raw.githubusercontent.com/skilzzzzz123-netizen/nba-injury-feed/main/'

    for tag, f in [
        ('espn_nba_player_boxscores', 'player_box_2027.csv'),
        ('espn_nba_player_boxscores', 'player_box_2026.csv'),
        ('espn_nba_team_boxscores', 'team_box_2027.csv'),
        ('espn_nba_schedules', 'nba_schedule_2027.csv'),
    ]:
        get(SD + tag + '/' + f, f)

    try:
        get(IF + 'attempts.csv', 'attempts.csv')
    except Exception:
        open(D + 'attempts.csv', 'w').write('url,status,saved\n')

    try:
        get(IF + 'props/snapshots.csv', 'props.csv')
    except Exception:
        open(D + 'props.csv', 'w').write('state,over_line,under_line,over_odds,under_odds,fetched_utc,fetched_et,player,market,over_book,under_book\n')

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
    def day(s): return dt.date.fromisoformat(s)

    def effects(R):
        by = defaultdict(list)
        for r in R: by[r['id']].append(r)
        agg = defaultdict(lambda: [0, 0])
        for L in by.values():
            if len(L) < 20: continue
            tot = sum(x['v'] for x in L); mins = sum(x['min'] for x in L); prev = None
            for x in L:
                exp = tot / mins * x['min']
                keys = ['H' if x['home'] else 'A']
                if prev and (day(x['date']) - day(prev)).days == 1: keys.append('B')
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
        t = tmp[r['id']]; t[0] = t[0] + r['v']; t[1] += r['min']; t[2] += 1
        posr[r['pos']][0] = posr[r['pos']][0] + r['v']; posr[r['pos']][1] += r['min']
    for i, (a, m, n) in tmp.items():
        if m >= 200: prior[i] = a / m
    POS = {k: a / m for k, (a, m) in posr.items()}
    h2h = defaultdict(list)
    for r in R26: h2h[(r['id'], r['opp'])].append(r)

    class State:
        def __init__(s):
            s.pl = defaultdict(list); s.allow = defaultdict(lambda: [np.zeros(7), set()])
            s.lg = [np.zeros(7), set()]; s.apos = defaultdict(lambda: [np.zeros(7), 0.0]); s.lpos = defaultdict(lambda: [np.zeros(7), 0.0])
        def add(s, r):
            s.pl[r['id']].append(r)
            a = s.allow[r['opp']]; a[0] += r['v']; a[1].add(r['gid'])
            s.lg[0] += r['v']; s.lg[1].add((r['gid'], r['team']))
            for d, k in ((s.apos, (r['opp'], r['pos'])), (s.lpos, r['pos'])):
                d[k][0] += r['v']; d[k][1] += r['min']
        def oppf(s, opp, pos):
            a, g = s.allow.get(opp, (None, set()))
            n = len(g)
            if not n or not s.lg[1]: return np.ones(7)
            lg = s.lg[0] / len(s.lg[1]); team = (a / n) / np.maximum(lg, 1e-9)
            x, m = s.apos.get((opp, pos), (np.zeros(7), 0)); y, m2 = s.lpos[pos]
            pf = (x / m) / np.maximum(y / m2, 1e-9) if m > 0 else np.ones(7)
            f = 0.6 * team + 0.4 * pf
            return np.clip(1 + (f - 1) * (n / (n + 12)) * 0.7, 0.85, 1.15)
        def predict(s, pid, pos, opp, home, date, prev=None):
            L = s.pl[pid]
            if len(L) < 5: return None
            mins = [x['min'] for x in L]
            em = 0.45 * np.mean(mins[-5:]) + 0.3 * np.mean(mins[-10:]) + 0.25 * np.mean(mins)
            w = np.array([0.5 ** ((len(L) - 1 - i) / 12) for i in range(len(L))])
            num = sum(wi * x['v'] for wi, x in zip(w, L)); den = float(sum(wi * x['min'] for wi, x in zip(w, L)))
            base = prior.get(pid, POS[pos]); K = 250 if pid in prior else 120
            rate = (num + base * K) / (den + K)
            f = s.oppf(opp, pos) * EFF['H' if home else 'A']
            b2b = (day(date) - day(prev or L[-1]['date'])).days == 1
            if b2b: f = f * EFF.get('B', 1)
            H = h2h.get((pid, opp), []) + [x for x in L if x['opp'] == opp]
            if H:
                hv = sum(x['v'] for x in H); hm = sum(x['min'] for x in H)
                ratio = (hv / hm + 0.02) / (rate + 0.02); n = len(H)
                f = f * np.clip(1 + (ratio - 1) * (n / (n + 6)) * 0.15, 0.92, 1.08)
            return em, em * rate * f, f

    S = State(); bt = []; PRED = {}; PRED_BY_DATE = defaultdict(list); XS = []; TG = defaultdict(list)
    team_score_hist = defaultdict(list)
    def regulars(t):
        last = TG[t][-10:]; ids = set().union(*last) if last else set(); out_ = {}
        for i in ids:
            L = S.pl[i]
            if not L or L[-1]['team'] != t or sum(i in g for g in last) < 3: continue
            m = float(np.mean([x['min'] for x in L[-10:]]))
            if m >= 20: out_[i] = m
        return out_
    def xval(pid, missing):
        h = [x.get('M', 0) for x in S.pl[pid][-10:]]
        return (missing - float(np.mean(h))) / 100 if h else 0.0

    dates = sorted({r['date'] for r in R27})
    TODAY = dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date().isoformat()
    byd = defaultdict(list)
    for r in R27: byd[r['date']].append(r)
    for d in dates:
        played_ = defaultdict(set)
        game_totals = defaultdict(lambda: defaultdict(float))
        for r in byd[d]:
            played_[r['team']].add(r['id'])
            game_totals[r['gid']][r['team']] += float(r['v'][0])
        for r in byd[d]:
            diff_est = 0.0
            th = team_score_hist[r['team']]; oh = team_score_hist[r['opp']]
            if th and oh:
                diff_est = abs(float(np.mean(th[-10:])) - float(np.mean(oh[-10:])))
            r['diff_est'] = diff_est
        for t, ids in played_.items():
            reg = regulars(t); M_ = sum(m for i, m in reg.items() if i not in ids)
            for r in byd[d]:
                if r['team'] == t: r['M'] = M_
        for r in byd[d]:
            o = S.predict(r['id'], r['pos'], r['opp'], r['home'], d)
            if o:
                key = (nm(r['name']), d)
                # Tuple layout: (mu, y, x_val, gid, team, diff_est, pid)
                entry = (o[1], r['v'], xval(r['id'], r['M']), r['gid'], r['team'], r['diff_est'], r['id'])
                PRED[key] = entry
                PRED_BY_DATE[nm(r['name'])].append((d, entry))
            if o and o[0] >= 15 and r['min'] >= 1:
                last = [x for x in S.pl[r['id']]]
                bt.append((d, o[1], r['v'], last, r['diff_est'])); XS.append(xval(r['id'], r['M']))
        for r in byd[d]: S.add(r)
        for gid, tm in game_totals.items():
            for t_abbr, pts_sum in tm.items():
                opp_pts = sum(v for k, v in tm.items() if k != t_abbr)
                team_score_hist[t_abbr].append(pts_sum - opp_pts)
        for t, ids in played_.items(): TG[t].append(ids)

    cut = dates[int(len(dates) * 0.6)]
    NK = len(KEYS); num_ = np.zeros(NK); den_ = np.zeros(NK)
    for b, x in zip(bt, XS):
        if b[0] < cut: num_ += x * b[1] * (b[2] - b[1]); den_ += (x * b[1]) ** 2
    BETA = np.clip(num_ / np.maximum(den_, 1e-9), -0.6, 0.6)
    BETA = BETA * np.array([1.0 if k == 'pts' else 0.0 for k in KEYS])
    def adj(mu, x): return mu * np.clip(1 + BETA * x, 0.8, 1.3)
    def mae(rs): return [round(float(np.mean([abs(m[i] - y[i]) for m, y in rs])), 4) for i in (0, 1, 2)]
    sel = [(b, x) for b, x in zip(bt, XS) if b[0] >= cut and x >= 0.2]
    MATE = [len(sel), mae([(b[1], b[2]) for b, x in sel]), mae([(adj(b[1], x), b[2]) for b, x in sel])]
    bt = [(b[0], adj(b[1], x), b[2], b[3], b[4]) for b, x in zip(bt, XS)]
    PRED = {k: (adj(v[0], v[2]), v[1], v[3], v[4], v[5], v[6]) for k, v in PRED.items()}

    # Train blowout factor on d < cut only, apply on d >= cut only if MAE improves
    train_high = [(b[1], b[2]) for b in bt if b[0] < cut and b[4] >= 7.0]
    test_high = [(b[1], b[2]) for b in bt if b[0] >= cut and b[4] >= 7.0]
    best_factor = 1.0
    blowout_adj_applied = False
    if train_high and test_high:
        candidates = [round(0.90 + 0.01 * i, 2) for i in range(16)]
        best_train_err = float('inf')
        for fac in candidates:
            err = float(np.mean([
                0.5 * abs(float(mu[0]) * fac - float(y[0])) + 0.5 * abs(float(mu[[0, 1, 2]].sum()) * fac - float(y[[0, 1, 2]].sum()))
                for mu, y in train_high
            ]))
            if err < best_train_err:
                best_train_err = err
                best_factor = fac
        raw_test_err = float(np.mean([
            0.5 * abs(float(mu[0]) - float(y[0])) + 0.5 * abs(float(mu[[0, 1, 2]].sum()) - float(y[[0, 1, 2]].sum()))
            for mu, y in test_high
        ]))
        adj_test_err = float(np.mean([
            0.5 * abs(float(mu[0]) * best_factor - float(y[0])) + 0.5 * abs(float(mu[[0, 1, 2]].sum()) * best_factor - float(y[[0, 1, 2]].sum()))
            for mu, y in test_high
        ]))
        if adj_test_err < raw_test_err:
            blowout_adj_applied = True
            bt = [
                (d_, (mu * best_factor if diff_e >= 7.0 else mu), y_, l_, diff_e)
                for d_, mu, y_, l_, diff_e in bt
            ]
            PRED = {
                k: ((v[0] * best_factor if v[5] >= 7.0 else v[0]), v[1], v[3], v[4], v[5], v[6])
                for k, v in PRED.items()
            }
        else:
            best_factor = 1.0
            PRED = {
                k: (v[0], v[1], v[3], v[4], v[5], v[6])
                for k, v in PRED.items()
            }
    else:
        PRED = {
            k: (v[0], v[1], v[3], v[4], v[5], v[6])
            for k, v in PRED.items()
        }

    def fit_k(mu, y):
        ex = np.sum((y - mu) ** 2 - mu)
        return float(np.sum(mu ** 2) / ex) if ex > 0 else 1000.0
    def cdf(mu, k, n):
        p = k / (k + mu); t = p ** k; s = t
        for i in range(n):
            t *= (i + k) / (i + 1) * (1 - p); s += t
        return min(1.0, s)

    K = {}; train = [b for b in bt if b[0] < cut]; test = [b for b in bt if b[0] >= cut]
    for m, ix in MK.items():
        K[m] = fit_k(np.array([b[1][ix].sum() for b in train]), np.array([b[2][ix].sum() for b in train]))

    pts_high, pts_norm, pra_high, pra_norm = [], [], [], []
    obs = []; model_only_preds = []; by_market_raw = defaultdict(list)
    for d, mu, y, _, diff_est in test:
        pts_err = abs(float(mu[0]) - float(y[0]))
        pra_err = abs(float(mu[[0, 1, 2]].sum()) - float(y[[0, 1, 2]].sum()))
        if diff_est >= 7.0:
            pts_high.append(pts_err); pra_high.append(pra_err)
        else:
            pts_norm.append(pts_err); pra_norm.append(pra_err)
        for m, ix in MK.items():
            a = mu[ix].sum(); v = y[ix].sum()
            for mult in (0.6, 0.8, 1.0, 1.2, 1.4):
                line = math.floor(a * mult) + 0.5
                po = 1 - cdf(a, K[m], int(line)); side = po >= 0.5
                p_side = po if side else 1 - po
                hit = int((v > line) == side)
                obs.append((p_side, hit, m))
                if mult == 1.0:
                    model_only_preds.append((p_side, hit))
                    if m in ('pts', 'reb', 'ast', 'tpm'):
                        by_market_raw[m].append((p_side, hit, abs(a - v)))

    BLOWOUT_STATS = {
        'n_high': len(pts_high),
        'n_normal': len(pts_norm),
        'pts_mae_high': round(float(np.mean(pts_high)), 4) if pts_high else None,
        'pts_mae_normal': round(float(np.mean(pts_norm)), 4) if pts_norm else None,
        'pra_mae_high': round(float(np.mean(pra_high)), 4) if pra_high else None,
        'pra_mae_normal': round(float(np.mean(pra_norm)), 4) if pra_norm else None,
        'blowout_factor': best_factor,
        'blowout_adj_applied': blowout_adj_applied,
    }

    o = pd.DataFrame(obs, columns=['p', 'hit', 'm'])
    o['bin'] = pd.cut(o.p, [0.5, 0.6, 0.7, 0.8, 0.9, 1.001], right=False)
    cal = o.groupby('bin', observed=True).agg(pred=('p', 'mean'), real=('hit', 'mean'), n=('hit', 'size'))
    CAL = [[round(float(a), 3), round(float(b), 3), int(c)] for a, b, c in cal.values]

    def calc_metrics(pairs):
        if not pairs:
            return {'n': 0, 'winrate': None, 'brier': None, 'logloss': None}
        mp = np.array([x[0] for x in pairs]); mh = np.array([x[1] for x in pairs])
        mp_c = np.clip(mp, 1e-6, 1 - 1e-6)
        return {
            'n': int(len(mh)),
            'winrate': round(float(mh.mean()), 3),
            'brier': round(float(np.mean((mp - mh) ** 2)), 4),
            'logloss': round(float(-np.mean(mh * np.log(mp_c) + (1 - mh) * np.log(1 - mp_c))), 4),
        }

    by_market = {}
    for m_key in ('pts', 'reb', 'ast', 'tpm'):
        rows_m = by_market_raw.get(m_key, [])
        base_m = calc_metrics([(p, h) for p, h, _ in rows_m])
        base_m['mae'] = round(float(np.mean([e for _, _, e in rows_m])), 4) if rows_m else None
        by_market[m_key] = base_m

    MODEL_ONLY = calc_metrics(model_only_preds)
    MODEL_ONLY['by_market'] = by_market

    TR = dt.timezone(dt.timedelta(hours=3))
    up = sch[(sch.status_type_completed.astype(str).str.lower() != 'true') & (sch.game_date >= TODAY) & (sch.game_date <= str(day(TODAY) + dt.timedelta(9))) & sch.home_abbreviation.isin(NBA) & sch.away_abbreviation.isin(NBA)].sort_values('date')
    done = sch[(sch.status_type_completed.astype(str).str.lower() == 'true') & sch.season_type.isin([2, 3, 5]) & sch.home_abbreviation.isin(NBA)].sort_values('date')
    lastgids = defaultdict(list)
    for r in done.itertuples():
        for t in (r.home_abbreviation, r.away_abbreviation): lastgids[t].append(int(r.game_id))
    cur = {i: L[-1]['team'] for i, L in S.pl.items()}
    played = defaultdict(set)
    for r in R27: played[r['id']].add(r['gid'])
    tdays = defaultdict(set)
    for r in sch.itertuples():
        for t in (r.home_abbreviation, r.away_abbreviation): tdays[t].add(str(r.game_date)[:10])

    games = []
    for g in up.itertuples():
        when = dt.datetime.fromisoformat(g.date.replace('Z', '+00:00')).astimezone(TR)
        gd = str(g.game_date)[:10]; h, a = g.home_abbreviation, g.away_abbreviation
        pls = []
        for i, t in cur.items():
            if t not in (h, a): continue
            L = S.pl[i]
            if len(L) < 5: continue
            y = str(day(gd) - dt.timedelta(1))
            o_ = S.predict(i, L[-1]['pos'], a if t == h else h, t == h, gd, y if y in tdays[t] else '2000-01-01')
            if not o_ or o_[0] < 14: continue
            miss = 0
            for gid in reversed(lastgids[t]):
                if gid in played[i]: break
                miss += 1
            if miss >= 8: continue
            of = S.oppf(a if t == h else h, L[-1]['pos'])
            pls.append([i, t, round(float(o_[0]), 1), [round(float(x), 3) for x in o_[1]], miss, [round(float(of[k]), 3) for k in (0, 1, 2, 3)]])
        pls.sort(key=lambda x: -x[3][0])
        games.append(dict(id=int(g.game_id), day=when.strftime('%Y-%m-%d'), time=when.strftime('%H:%M'), us=gd, h=h, a=a, pl=pls, b2b=[int(str(day(gd) - dt.timedelta(1)) in tdays[t]) for t in (a, h)]))

    PM = {'points': 'pts', 'rebounds': 'reb', 'assists': 'ast', '3-pointers': 'tpm', 'points,-rebounds,-&-assists': 'pra', 'points-&-rebounds': 'pr', 'points-&-assists': 'pa', 'rebounds-&-assists': 'ra'}
    pr = pd.read_csv(D + 'props.csv')
    ODDS_STATUS = 'snapshots'; ODDS_WARNING = None; ODDS_REMAINING = prev_remaining

    def is_props_stale(df):
        if df.empty or 'fetched_utc' not in df.columns: return True
        ts = pd.to_datetime(df['fetched_utc'], utc=True, errors='coerce').dropna()
        if ts.empty: return True
        return (dt.datetime.now(dt.timezone.utc) - ts.max().to_pydatetime()).total_seconds() / 3600.0 > 6.0

    if is_props_stale(pr):
        api_key = os.environ.get('ODDS_API_KEY', '').strip()
        if not api_key:
            ODDS_STATUS = 'model_only'; ODDS_WARNING = 'Çizgiler güncel değil (ODDS_API_KEY tanımlı değil).'
        elif isinstance(prev_remaining, int) and prev_remaining <= 150:
            ODDS_STATUS = 'model_only'; ODDS_WARNING = f'Kota koruma aktif (kalan {prev_remaining} istek <= 150); yedek API atlandı.'
        else:
            try:
                events_path = D + 'odds_events.json'
                ev_hdr = D + 'odds_events.hdr'
                rc_ev, rem_ev = curl_with_headers(
                    f'https://api.the-odds-api.com/v4/sports/basketball_nba/events?apiKey={api_key}',
                    events_path, ev_hdr
                )
                if rem_ev is not None: ODDS_REMAINING = rem_ev
                if rc_ev != 0: raise RuntimeError('events request failed')
                ev_list = json.load(open(events_path))
                fb_rows = []
                now_utc_str = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
                now_et_str = dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).strftime('%Y-%m-%d %H:%M:%S')
                mkt_map = {'player_points': 'points', 'player_rebounds': 'rebounds', 'player_assists': 'assists', 'player_threes': '3-pointers', 'player_points_rebounds_assists': 'points,-rebounds,-&-assists'}
                for ev in ev_list[:6]:
                    eid = ev.get('id')
                    if not eid: continue
                    op_path = D + f'odds_{eid}.json'
                    op_hdr = D + f'odds_{eid}.hdr'
                    rc, rem_op = curl_with_headers(
                        f'https://api.the-odds-api.com/v4/sports/basketball_nba/events/{eid}/odds?apiKey={api_key}&regions=us&markets={",".join(mkt_map.keys())}&oddsFormat=american',
                        op_path, op_hdr
                    )
                    if rem_op is not None: ODDS_REMAINING = rem_op
                    if rc != 0: continue
                    payload = json.load(open(op_path))
                    for bk in payload.get('bookmakers', []):
                        bname = bk.get('title', 'OddsAPI')
                        for mk in bk.get('markets', []):
                            m_lbl = mkt_map.get(mk.get('key'))
                            if not m_lbl: continue
                            by_player = defaultdict(dict)
                            for oc in mk.get('outcomes', []):
                                pname, side, pt, pr_odds = oc.get('description'), oc.get('name'), oc.get('point'), oc.get('price')
                                if pname is not None and pt is not None and pr_odds is not None:
                                    by_player[(pname, pt)][side] = pr_odds
                            for (pname, pt), sides in by_player.items():
                                if 'Over' in sides and 'Under' in sides:
                                    fb_rows.append(dict(state='Pregame', player=pname, market=m_lbl, over_line=pt, under_line=pt, over_odds=sides['Over'], under_odds=sides['Under'], over_book=bname, under_book=bname, fetched_utc=now_utc_str, fetched_et=now_et_str))
                if fb_rows:
                    pr = pd.DataFrame(fb_rows); ODDS_STATUS = 'odds_api_fallback'; ODDS_WARNING = 'snapshots.csv güncel değil; The Odds API yedeği kullanıldı.'
                else:
                    ODDS_STATUS = 'model_only'; ODDS_WARNING = 'Çizgiler güncel değil (The Odds API oyuncu prop döndürmedi).'
            except Exception:
                ODDS_STATUS = 'model_only'; ODDS_WARNING = 'Çizgiler güncel değil (The Odds API yedek isteği başarısız).'

    def dec(a):
        a = float(str(a).replace('+', '')) if str(a).lower() != 'even' else 100
        return 1 + (a / 100 if a > 0 else 100 / -a)

    def match_pred(player_key, date_str):
        q = PRED.get((player_key, date_str))
        if q:
            return q
        cand = PRED_BY_DATE.get(player_key, [])
        if not cand:
            return None
        try:
            target = dt.date.fromisoformat(date_str)
        except Exception:
            return None
        best_entry = None
        best_diff = 999
        for d_cand, entry in cand:
            try:
                diff_days = abs((dt.date.fromisoformat(d_cand) - target).days)
            except Exception:
                continue
            if diff_days <= 1 and diff_days < best_diff:
                best_diff = diff_days
                best_entry = entry
        return best_entry

    BT = {t: [0, 0, 0.0] for t in (0, 0.05, 0.10, 0.20)}
    LINES = defaultdict(dict); H = []; W = 0.2; ALT = [0.0, 0.0, 0]; MBT = []; mbt_from = None
    clv_edges = []; lined_keys = set()

    if not pr.empty and {'state', 'over_line', 'under_line', 'over_odds', 'under_odds', 'fetched_utc', 'fetched_et', 'player', 'market'}.issubset(pr.columns):
        pr = pr[pr.state == 'Pregame'].dropna(subset=['over_line', 'under_line', 'over_odds', 'under_odds']).sort_values('fetched_utc')
        if not pr.empty:
            pr['d'] = pr.fetched_et.astype(str).str[:10]; pr['k'] = pr.player.map(nm); pr['m'] = pr.market.map(PM)
            pr = pr.dropna(subset=['m']).drop_duplicates(['d', 'k', 'm'], keep='last')
            mbt_from = pr.d.min() if not pr.empty else None
            def fair(o_, u_):
                a_, b_ = 1 / o_, 1 / u_; return a_ / (a_ + b_)
            for r in pr.itertuples():
                lined_keys.add((r.k, r.d, r.m))
                q = match_pred(r.k, r.d)
                if not q: continue
                mu, y = q[0], q[1]; ix = MK[r.m]; a_ = mu[ix].sum(); v_ = y[ix].sum(); cands = []
                p_over_model = 1 - cdf(a_, K[r.m], int(math.floor(r.over_line)))
                try:
                    po_mkt = fair(dec(r.over_odds), dec(r.under_odds))
                    clv_edges.append(p_over_model - po_mkt)
                except Exception:
                    pass
                for side, line, od in (('o', r.over_line, r.over_odds), ('u', r.under_line, r.under_odds)):
                    p = 1 - cdf(a_, K[r.m], int(math.floor(line)))
                    if side == 'u': p = 1 - p if line % 1 else cdf(a_, K[r.m], int(line) - 1)
                    if v_ == line: continue
                    o_ = dec(od); cands.append((p * o_ - 1, (v_ > line) == (side == 'o'), o_))
                if not cands: continue
                ev, win, o_ = max(cands)
                for t in BT:
                    if ev > t: BT[t][0] += 1; BT[t][1] += int(win); BT[t][2] += (o_ - 1) if win else -1
            MBT = [[t, n, round(w / n, 3), round(pl / n, 3)] for t, (n, w, pl) in BT.items() if n]
            for r in pr[pr.d >= TODAY].itertuples():
                LINES[(r.d, r.k)][r.m] = [float(r.over_line), round(dec(r.over_odds), 2), r.over_book, float(r.under_line), round(dec(r.under_odds), 2), r.under_book]
            def mkt_mu(mk, line, po):
                lo, hi = 0.01, 90.0
                for _ in range(40):
                    md = (lo + hi) / 2
                    if 1 - cdf(md, K[mk], int(math.floor(line))) < po: lo = md
                    else: hi = md
                return md
            for r in pr.itertuples():
                q = match_pred(r.k, r.d)
                if not q or r.over_line != r.under_line or r.over_line % 1 == 0: continue
                mu, y = q[0], q[1]; ix = MK[r.m]; po = fair(dec(r.over_odds), dec(r.under_odds))
                H.append((r.d, r.m, float(r.over_line), po, mkt_mu(r.m, r.over_line, po), float(mu[ix].sum()), float(y[ix].sum())))
            ds = sorted({h[0] for h in H})
            if len(ds) >= 2:
                split = ds[int(len(ds) * 0.6)]
                def ll(w, rs):
                    if not rs: return 999.0
                    t = 0.0
                    for d_, m, l, po, mm, mu, y in rs:
                        p = 1 - cdf(w * mu + (1 - w) * mm, K[m], int(l)); p = min(0.999, max(0.001, p))
                        t -= math.log(p if y > l else 1 - p)
                    return t / len(rs)
                tr = [h for h in H if h[0] < split]; te = [h for h in H if h[0] >= split]
                if tr and te:
                    W = min([i / 10 for i in range(11)], key=lambda w: ll(w, tr))
                    tot = hitn = 0; sp = 0.0
                    for d_, m, l, po, mm, mu, y in te:
                        mean_ = W * mu + (1 - W) * mm; best_ = None
                        for x in range(0, 80):
                            ln = x + 0.5; p = 1 - cdf(mean_, K[m], x)
                            if p > 0 and 0.93 / p >= 1.30: best_ = (ln, p); break
                        if best_ and best_[1] >= 0.58:
                            tot += 1; hitn += int(y > best_[0]); sp += best_[1]
                    if tot: ALT = [round(sp / tot, 3), round(hitn / tot, 3), tot]
            for (d_, k_), D_ in LINES.items():
                for m, v in D_.items():
                    po = fair(v[1], v[4]); v.append(round(mkt_mu(m, v[0], po), 3))

    CLV_SUMMARY = {
        'n': len(clv_edges),
        'avg_edge': round(float(np.mean(clv_edges)), 4) if clv_edges else None,
    }

    by_day_picks = defaultdict(list)
    for (k_name, d_str), val in PRED.items():
        if d_str < cut: continue
        mu, y, gid = val[0], val[1], val[2]
        for m_key in ('pts', 'reb', 'ast', 'tpm'):
            ix = MK[m_key]; a_ = float(mu[ix].sum()); v_ = float(y[ix].sum()); line = math.floor(a_) + 0.5
            p_over = 1 - cdf(a_, K[m_key], int(line)); side_over = p_over >= 0.5
            p_hit = p_over if side_over else (1 - p_over); est_odds = 0.93 / max(p_hit, 1e-6)
            if 1.25 <= est_odds <= 1.75 and p_hit >= 0.56:
                won = (v_ > line) if side_over else (v_ < line)
                is_lined = (k_name, d_str, m_key) in lined_keys
                by_day_picks[d_str].append((gid, p_hit, round(est_odds, 2), int(won), is_lined))

    coupons_n = coupons_won = 0; coupons_profit = 0.0; coupons_odds_sum = 0.0
    lined_coupons = 0; model_only_coupons = 0
    for d_str in sorted(by_day_picks):
        picks = sorted(by_day_picks[d_str], key=lambda x: -x[1])
        chosen = []; used_gids = set(); prod_odds = 1.0
        for gid, p_hit, od, won, is_lined in picks:
            if gid in used_gids: continue
            if prod_odds * od <= 2.65:
                chosen.append((od, won, is_lined)); used_gids.add(gid); prod_odds *= od
            if len(chosen) == 3 and 2.00 <= prod_odds <= 2.50: break
        if len(chosen) >= 2 and 2.00 <= prod_odds <= 2.50:
            coupons_n += 1
            coupons_odds_sum += prod_odds
            if all(c[2] for c in chosen):
                lined_coupons += 1
            else:
                model_only_coupons += 1
            if all(c[1] == 1 for c in chosen):
                coupons_won += 1; coupons_profit += (prod_odds - 1.0)
            else:
                coupons_profit -= 1.0

    COUPON_BACKTEST = {
        'coupons': coupons_n,
        'winrate': round(coupons_won / coupons_n, 3) if coupons_n else None,
        'roi': round(coupons_profit / coupons_n, 3) if coupons_n else None,
        'avg_odds': round(coupons_odds_sum / coupons_n, 2) if coupons_n else None,
        'sample_size_warning': coupons_n < 50,
        'lined_count': lined_coupons,
        'model_only_count': model_only_coupons,
        'rule': 'distinct_games_2_to_3_legs_odds_2.00_2.50',
    }

    from zoneinfo import ZoneInfo
    def ensure_pypdf():
        try: import pypdf
        except ImportError: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pypdf'], check=True)
    def pdf_words(path):
        import pypdf
        return ' '.join(pg.extract_text() or '' for pg in pypdf.PdfReader(path).pages).split()
    def from_nba():
        ensure_pypdf()
        now = dt.datetime.now(ZoneInfo('America/New_York'))
        t = now.replace(minute=now.minute // 15 * 15, second=0, microsecond=0)
        for k in range(120):
            x = t - dt.timedelta(minutes=15 * k)
            u = f"https://ak-static.cms.nba.com/referee/injury/Injury-Report_{x:%Y-%m-%d}_{x:%I}_{x:%M}{x:%p}.pdf"
            rc = subprocess.run(['curl', '-sSfL', '-m', '20', '-A', 'Mozilla/5.0', '-o', D + 'inj.pdf', u], capture_output=True).returncode
            if rc == 0: return pdf_words(D + 'inj.pdf'), (x.date().isoformat(), x.hour, x.minute), 'NBA'
            if rc not in (22,): break
        return None
    def from_feed():
        a = pd.read_csv(D + 'attempts.csv'); a = a[(a.status == 200) & (a.saved == 'yes')]
        if a.empty: return [], (TODAY, 0, 0), 'yok'
        def rkey(u):
            x = re.search(r'(\d{4}-\d\d-\d\d)_(\d\d)_(\d\d)([AP]M)', str(u))
            if not x: return ('', 0, 0)
            d_, h, m, ap = x.groups(); return (d_, int(h) % 12 + (12 if ap == 'PM' else 0), int(m))
        u = max(a.url, key=rkey); fn = str(u).split('/')[-1][:-4]
        try:
            get(IF + f'text/{rkey(u)[0]}/{fn}.txt', 'inj.csv')
            return pd.read_csv(D + 'inj.csv').text.astype(str).tolist(), rkey(u), 'arşiv'
        except Exception:
            return [], rkey(u), 'arşiv-yok'

    words, ET, SRC = from_nba() or from_feed()
    flat = re.sub(r'[^a-z,]', '', unicodedata.normalize('NFKD', ''.join(words)).encode('ascii', 'ignore').decode().lower())
    def injury(name):
        parts = name.split(' ')
        first, last = norm(parts[0]), norm(''.join(parts[1:]))
        x = re.search(re.escape(last) + ',' + re.escape(first) + r'(outfor|out|doubtful|questionable|probable|available)', flat)
        return {'outfor': 'Out', 'out': 'Out', 'doubtful': 'Doubtful', 'questionable': 'Questionable', 'probable': 'Probable', 'available': 'Available'}[x.group(1)] if x else None

    REPORT = f'{ET[0]} {ET[1]:02d}:{ET[2]:02d} ET ({SRC})'
    for g in games:
        for p in g['pl']:
            nmx = S.pl[p[0]][-1]['name']
            st = injury(nmx) if (g['us'] == ET[0] or day(g['us']) <= day(ET[0]) + dt.timedelta(1)) else None
            L_ = LINES.get((g['us'], nm(nmx)), {})
            p.extend([st, L_, []])
        if day(g['us']) <= day(ET[0]) + dt.timedelta(1):
            for t in (g['h'], g['a']):
                reg = regulars(t)
                outs = {i: m for i, m in reg.items() if injury(S.pl[i][-1]['name']) in ('Out', 'Doubtful')}
                M_ = sum(outs.values())
                for p in g['pl']:
                    if p[1] != t or p[0] in outs: continue
                    x = xval(p[0], M_)
                    p[3] = [round(float(v), 3) for v in adj(np.array(p[3]), x)]
                    p[8] = [S.pl[i][-1]['name'] for i in outs]

    teams = {}
    tb = pd.read_csv(D + 'team_box_2027.csv', low_memory=False)
    tb = tb[tb.season_type.isin([2, 3, 5]) & tb.team_abbreviation.isin(NBA)].sort_values('game_date_time')
    for t, x in tb.groupby('team_abbreviation'):
        poss = x.field_goals_attempted - x.offensive_rebounds + x.total_turnovers + 0.44 * x.free_throws_attempted
        def av(z):
            return dict(pf=round(z.team_score.mean(), 1), pa=round(z.opponent_team_score.mean(), 1), w=int((z.team_score > z.opponent_team_score).sum()), l=int((z.team_score < z.opponent_team_score).sum()))
        opp = tb[tb.opponent_team_abbreviation == t]
        teams[t] = dict(name=x.team_display_name.iloc[-1], all=av(x), l5=av(x.tail(5)), home=av(x[x.team_home_away == 'home']), away=av(x[x.team_home_away == 'away']), pace=round(float(poss.mean()), 1), reb=round(x.total_rebounds.mean(), 1), ast=round(x.assists.mean(), 1), tpm=round(x.three_point_field_goals_made.mean(), 1), orb=round(opp.total_rebounds.mean(), 1), oast=round(opp.assists.mean(), 1), otpm=round(opp.three_point_field_goals_made.mean(), 1), last=str(x.game_date.iloc[-1])[:10], form=''.join('G' if r.team_score > r.opponent_team_score else 'M' for r in x.tail(5).itertuples()))

    meet = []
    for d_ in (p26, p27):
        for r in d_[['game_id', 'game_date', 'team_abbreviation', 'opponent_team_abbreviation', 'team_score', 'opponent_team_score', 'home_away']].drop_duplicates(['game_id', 'team_abbreviation']).itertuples():
            if r.home_away == 'home' and r.team_score == r.team_score:
                meet.append([str(r.game_date)[:10], r.team_abbreviation, r.opponent_team_abbreviation, int(r.team_score), int(r.opponent_team_score)])
    meet.sort()

    ids = {p[0] for g in games for p in g['pl']}
    players = {}; allrows = defaultdict(list)
    for r in R26 + R27:
        if r['id'] in ids: allrows[r['id']].append(r)
    for i, L in allrows.items():
        players[i] = dict(n=L[-1]['name'], pos=L[-1]['pos'], log=[[x['date'], x['opp'], x['home'], int(round(x['min']))] + [int(v) for v in x['v']] + [x['season'], int(x['start'])] for x in L])

    data = dict(
        asof=max(dates), games=games, teams=teams, players=players, meet=meet,
        K={k: round(v, 2) for k, v in K.items()}, cal=CAL, ntest=len(o), testfrom=cut,
        mbt=MBT, mate=MATE, W=W, alt=ALT, mbt_from=mbt_from,
        odds_status=ODDS_STATUS, odds_warning=ODDS_WARNING, odds_remaining=ODDS_REMAINING,
        model_only_stats=MODEL_ONLY, coupon_backtest=COUPON_BACKTEST,
        blowout_stats=BLOWOUT_STATS, clv_summary=CLV_SUMMARY,
        report=REPORT, built=dt.datetime.now(dt.timezone(dt.timedelta(hours=3))).strftime('%d.%m %H:%M')
    )
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(data, f, separators=(',', ':'), ensure_ascii=False)
    print(len(games), 'games', len(players), 'players', 'odds:', ODDS_STATUS, 'remaining:', ODDS_REMAINING, 'blowout:', BLOWOUT_STATS, 'clv:', CLV_SUMMARY, 'coupons:', COUPON_BACKTEST)

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        write_fallback_json('error', 'build.py hata verdi; yedek/önceki veri korundu.', str(e))
