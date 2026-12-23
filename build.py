import pandas as pd, numpy as np, json, math, datetime as dt, sys
from collections import defaultdict
D='/tmp/nbadata/'
import os,subprocess,re,unicodedata
os.makedirs(D,exist_ok=True)
def get(url,name): subprocess.run(['curl','-sSfL','-m','200','-o',D+name,url],check=True)
SD='https://github.com/sportsdataverse/sportsdataverse-data/releases/download/'
IF='https://raw.githubusercontent.com/skilzzzzz123-netizen/nba-injury-feed/main/'
for tag,f in [('espn_nba_player_boxscores','player_box_2027.csv'),('espn_nba_player_boxscores','player_box_2026.csv'),('espn_nba_team_boxscores','team_box_2027.csv'),('espn_nba_schedules','nba_schedule_2027.csv')]: get(SD+tag+'/'+f,f)
get(IF+'attempts.csv','attempts.csv'); get(IF+'props/snapshots.csv','props.csv')
def norm(x): return re.sub(r'[^a-z]','',unicodedata.normalize('NFKD',str(x)).encode('ascii','ignore').decode().lower())
def nm(x): return re.sub(r'(jr|sr|iii|ii|iv)$','',norm(x))
def load(y):
    d=pd.read_csv(D+f'player_box_{y}.csv',low_memory=False)
    d=d[d.season_type.isin([2,3,5])]
    d=d[d.team_abbreviation.notna()]
    return d
p26,p27=load(2026),load(2027)
sch=pd.read_csv(D+'nba_schedule_2027.csv',low_memory=False)
NBA=set(sch[sch.season_type==2].home_abbreviation)&set(sch[sch.season_type==2].away_abbreviation)
p26=p26[p26.team_abbreviation.isin(NBA)];p27=p27[p27.team_abbreviation.isin(NBA)]
KEYS=['pts','reb','ast','tpm','stl','blk','tov']
COLS=['points','rebounds','assists','three_point_field_goals_made','steals','blocks','turnovers']
MK={'pts':[0],'reb':[1],'ast':[2],'tpm':[3],'pra':[0,1,2],'pr':[0,1],'pa':[0,2],'ra':[1,2],'stl':[4],'blk':[5],'sb':[4,5],'tov':[6]}
def rows(d,season):
    out=[]
    for r in d.itertuples():
        m=r.minutes
        if str(r.did_not_play).lower()=='true' or not (m==m) or m<=0: continue
        v=[getattr(r,c) for c in COLS]
        if any(x!=x for x in v): continue
        pos=str(r.athlete_position_abbreviation)
        pos='G' if 'G' in pos else ('C' if pos=='C' else 'F')
        out.append(dict(id=int(r.athlete_id),name=r.athlete_display_name,pos=pos,team=r.team_abbreviation,opp=r.opponent_team_abbreviation,
          home=int(r.home_away=='home'),date=str(r.game_date)[:10],min=float(m),v=np.array(v,float),gid=int(r.game_id),season=season,start=str(r.starter).lower()=='true'))
    return sorted(out,key=lambda x:x['date'])
R26,R27=rows(p26,26),rows(p27,27)
def day(s): return dt.date.fromisoformat(s)
# home/away and back-to-back effects from last season (within player)
def effects(R):
    by=defaultdict(list)
    for r in R: by[r['id']].append(r)
    agg=defaultdict(lambda:[0,0])
    for L in by.values():
        if len(L)<20: continue
        tot=sum(x['v'] for x in L); mins=sum(x['min'] for x in L); prev=None
        for x in L:
            exp=tot/mins*x['min']
            keys=['H' if x['home'] else 'A']
            if prev and (day(x['date'])-day(prev)).days==1: keys.append('B')
            prev=x['date']
            for k in keys: agg[k][0]=agg[k][0]+x['v']; agg[k][1]=agg[k][1]+exp
    return {k:np.clip(a/b,0.9,1.1) for k,(a,b) in agg.items()}
EFF=effects(R26)
# priors from last season
prior={}
tmp=defaultdict(lambda:[0,0,0])
posr=defaultdict(lambda:[0,0])
for r in R26:
    t=tmp[r['id']];t[0]=t[0]+r['v'];t[1]+=r['min'];t[2]+=1
    posr[r['pos']][0]=posr[r['pos']][0]+r['v'];posr[r['pos']][1]+=r['min']
for i,(a,m,n) in tmp.items():
    if m>=200: prior[i]=a/m
POS={k:a/m for k,(a,m) in posr.items()}
h2h=defaultdict(list)
for r in R26: h2h[(r['id'],r['opp'])].append(r)
class State:
    def __init__(s):
        s.pl=defaultdict(list); s.allow=defaultdict(lambda:[np.zeros(7),set()]); s.lg=[np.zeros(7),set()]
        s.apos=defaultdict(lambda:[np.zeros(7),0.0]); s.lpos=defaultdict(lambda:[np.zeros(7),0.0])
    def add(s,r):
        s.pl[r['id']].append(r)
        a=s.allow[r['opp']];a[0]+=r['v'];a[1].add(r['gid'])
        s.lg[0]+=r['v'];s.lg[1].add((r['gid'],r['team']))
        for d,k in ((s.apos,(r['opp'],r['pos'])),(s.lpos,r['pos'])):
            d[k][0]+=r['v'];d[k][1]+=r['min']
    def oppf(s,opp,pos):
        a,g=s.allow.get(opp,(None,set()))
        n=len(g)
        if not n or not s.lg[1]: return np.ones(7)
        lg=s.lg[0]/len(s.lg[1]); team=(a/n)/np.maximum(lg,1e-9)
        x,m=s.apos.get((opp,pos),(np.zeros(7),0)); y,m2=s.lpos[pos]
        pf=(x/m)/np.maximum(y/m2,1e-9) if m>0 else np.ones(7)
        f=0.6*team+0.4*pf
        return np.clip(1+(f-1)*(n/(n+12))*0.7,0.85,1.15)
    def predict(s,pid,pos,opp,home,date,prev=None):
        L=s.pl[pid]
        if len(L)<5: return None
        mins=[x['min'] for x in L]
        em=0.45*np.mean(mins[-5:])+0.3*np.mean(mins[-10:])+0.25*np.mean(mins)
        w=np.array([0.5**((len(L)-1-i)/12) for i in range(len(L))])
        num=sum(wi*x['v'] for wi,x in zip(w,L)); den=float(sum(wi*x['min'] for wi,x in zip(w,L)))
        base=prior.get(pid,POS[pos]); K=250 if pid in prior else 120
        rate=(num+base*K)/(den+K)
        f=s.oppf(opp,pos)*EFF['H' if home else 'A']
        b2b=(day(date)-day(prev or L[-1]['date'])).days==1
        if b2b: f=f*EFF.get('B',1)
        H=h2h.get((pid,opp),[])+[x for x in L if x['opp']==opp]
        if H:
            hv=sum(x['v'] for x in H); hm=sum(x['min'] for x in H)
            ratio=(hv/hm+0.02)/(rate+0.02); n=len(H)
            f=f*np.clip(1+(ratio-1)*(n/(n+6))*0.15,0.92,1.08)
        return em, em*rate*f, f
# walk-forward backtest
S=State(); bt=[];PRED={};XS=[]
TG=defaultdict(list)  # team -> [set of player ids] per game
def regulars(t):
    last=TG[t][-10:]; ids=set().union(*last) if last else set(); out_={}
    for i in ids:
        L=S.pl[i]
        if not L or L[-1]['team']!=t or sum(i in g for g in last)<3: continue
        m=float(np.mean([x['min'] for x in L[-10:]]))
        if m>=20: out_[i]=m
    return out_
def xval(pid,missing):
    h=[x.get('M',0) for x in S.pl[pid][-10:]]
    return (missing-float(np.mean(h)))/100 if h else 0.0
dates=sorted({r['date'] for r in R27})
TODAY=dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date().isoformat()
byd=defaultdict(list)
for r in R27: byd[r['date']].append(r)
for d in dates:
    played_=defaultdict(set)
    for r in byd[d]: played_[r['team']].add(r['id'])
    for t,ids in played_.items():
        reg=regulars(t); M_=sum(m for i,m in reg.items() if i not in ids)
        for r in byd[d]:
            if r['team']==t: r['M']=M_
    for r in byd[d]:
        o=S.predict(r['id'],r['pos'],r['opp'],r['home'],d)
        if o: PRED[(nm(r['name']),d)]=(o[1],r['v'],xval(r['id'],r['M']))
        if o and o[0]>=15 and r['min']>=1:
            last=[x for x in S.pl[r['id']]]
            bt.append((d,o[1],r['v'],last)); XS.append(xval(r['id'],r['M']))
    for r in byd[d]: S.add(r)
    for t,ids in played_.items(): TG[t].append(ids)
cut=dates[int(len(dates)*0.6)]
NK=len(KEYS); num_=np.zeros(NK); den_=np.zeros(NK)
for b,x in zip(bt,XS):
    if b[0]<cut: num_+=x*b[1]*(b[2]-b[1]); den_+=(x*b[1])**2
BETA=np.clip(num_/np.maximum(den_,1e-9),-0.6,0.6)
BETA=BETA*np.array([1.0 if k=='pts' else 0.0 for k in KEYS])   # only points improved out of sample
def adj(mu,x): return mu*np.clip(1+BETA*x,0.8,1.3)
def mae(rs): return [round(float(np.mean([abs(m[i]-y[i]) for m,y in rs])),4) for i in (0,1,2)]
sel=[(b,x) for b,x in zip(bt,XS) if b[0]>=cut and x>=0.2]
MATE=[len(sel),mae([(b[1],b[2]) for b,x in sel]),mae([(adj(b[1],x),b[2]) for b,x in sel])]
print('beta',dict(zip(KEYS,np.round(BETA,3))),'teammate test n/before/after (pts,reb,ast)',MATE)
bt=[(b[0],adj(b[1],x),b[2],b[3]) for b,x in zip(bt,XS)]
PRED={k:(adj(v[0],v[2]),v[1]) for k,v in PRED.items()}
def fit_k(mu,y):
    ex=np.sum((y-mu)**2-mu); 
    return float(np.sum(mu**2)/ex) if ex>0 else 1000.0
def cdf(mu,k,n):
    # P(X<=n), negative binomial
    p=k/(k+mu); t=p**k; s=t
    for i in range(n):
        t*= (i+k)/(i+1)*(1-p); s+=t
    return min(1.0,s)
K={}; train=[b for b in bt if b[0]<cut]; test=[b for b in bt if b[0]>=cut]
for m,ix in MK.items():
    K[m]=fit_k(np.array([b[1][ix].sum() for b in train]),np.array([b[2][ix].sum() for b in train]))
# calibration on held-out games, lines around the projection
obs=[]
for d,mu,y,_ in test:
    for m,ix in MK.items():
        a=mu[ix].sum(); v=y[ix].sum()
        for mult in (0.6,0.8,1.0,1.2,1.4):
            line=math.floor(a*mult)+0.5
            po=1-cdf(a,K[m],int(line)); side=po>=0.5
            obs.append((po if side else 1-po, int((v>line)==side), m))
o=pd.DataFrame(obs,columns=['p','hit','m'])
o['bin']=pd.cut(o.p,[0.5,0.6,0.7,0.8,0.9,1.001],right=False)
cal=o.groupby('bin',observed=True).agg(pred=('p','mean'),real=('hit','mean'),n=('hit','size'))
print(cal); print('test start',cut,'n games',len(test)); print({k:round(v,1) for k,v in K.items()}); print({k:np.round(v,3) for k,v in EFF.items()})
CAL=[[round(float(a),3),round(float(b),3),int(c)] for a,b,c in cal.values]
# accuracy vs naive season average
e1=np.mean([abs(b[1][0]-b[2][0]) for b in test]); e2=np.mean([abs(np.mean([x['v'][0] for x in b[3]])-b[2][0]) for b in test]); print('pts MAE model',e1,'season avg',e2)
# ---- upcoming
TR=dt.timezone(dt.timedelta(hours=3))
up=sch[(sch.status_type_completed.astype(str).str.lower()!='true')&(sch.game_date>=TODAY)&(sch.game_date<=str(day(TODAY)+dt.timedelta(9)))&sch.home_abbreviation.isin(NBA)&sch.away_abbreviation.isin(NBA)].sort_values('date')
done=sch[(sch.status_type_completed.astype(str).str.lower()=='true')&sch.season_type.isin([2,3,5])&sch.home_abbreviation.isin(NBA)].sort_values('date')
lastgids=defaultdict(list)
for r in done.itertuples():
    for t in (r.home_abbreviation,r.away_abbreviation): lastgids[t].append(int(r.game_id))
cur={}
for i,L in S.pl.items(): cur[i]=L[-1]['team']
played=defaultdict(set)
for r in R27: played[(r['id'])].add(r['gid'])
games=[]
tdays=defaultdict(set)
for r in sch.itertuples():
    for t in (r.home_abbreviation,r.away_abbreviation): tdays[t].add(str(r.game_date)[:10])
for g in up.itertuples():
    when=dt.datetime.fromisoformat(g.date.replace('Z','+00:00')).astimezone(TR)
    gd=str(g.game_date)[:10]; h,a=g.home_abbreviation,g.away_abbreviation
    pls=[]
    for i,t in cur.items():
        if t not in (h,a): continue
        L=S.pl[i]; 
        if len(L)<5: continue
        y=str(day(gd)-dt.timedelta(1))
        o_=S.predict(i,L[-1]['pos'],a if t==h else h,t==h,gd,y if y in tdays[t] else '2000-01-01')
        if not o_ or o_[0]<14: continue
        miss=0
        for gid in reversed(lastgids[t]):
            if gid in played[i]: break
            miss+=1
        if miss>=8: continue
        of=S.oppf(a if t==h else h,L[-1]['pos'])
        pls.append([i,t,round(float(o_[0]),1),[round(float(x),3) for x in o_[1]],miss,[round(float(of[k]),3) for k in (0,1,2,3)]])
    pls.sort(key=lambda x:-x[3][0])
    games.append(dict(id=int(g.game_id),day=when.strftime('%Y-%m-%d'),time=when.strftime('%H:%M'),us=gd,h=h,a=a,pl=pls,b2b=[int(str(day(gd)-dt.timedelta(1)) in tdays[t]) for t in (a,h)]))

# ---- real sportsbook lines
PM={'points':'pts','rebounds':'reb','assists':'ast','3-pointers':'tpm','points,-rebounds,-&-assists':'pra','points-&-rebounds':'pr','points-&-assists':'pa','rebounds-&-assists':'ra'}
pr=pd.read_csv(D+'props.csv'); pr=pr[pr.state=='Pregame'].dropna(subset=['over_line','under_line','over_odds','under_odds']).sort_values('fetched_utc')
pr['d']=pr.fetched_et.str[:10]; pr['k']=pr.player.map(nm); pr['m']=pr.market.map(PM)
pr=pr.dropna(subset=['m']).drop_duplicates(['d','k','m'],keep='last')
def dec(a):
    a=float(str(a).replace('+','')) if str(a).lower()!='even' else 100
    return 1+(a/100 if a>0 else 100/-a)
BT={t:[0,0,0.0] for t in (0,0.05,0.10,0.20)}; mk=[0,0]
for r in pr.itertuples():
    q=PRED.get((r.k,r.d))
    if not q: continue
    mu,y=q; ix=MK[r.m]; a=mu[ix].sum(); v=y[ix].sum()
    cands=[]
    for side,line,od in (('o',r.over_line,r.over_odds),('u',r.under_line,r.under_odds)):
        p=1-cdf(a,K[r.m],int(math.floor(line)))
        if side=='u': p=1-p if line%1 else cdf(a,K[r.m],int(line)-1)
        if v==line: continue
        o_=dec(od); cands.append((p*o_-1,(v>line)==(side=='o'),o_))
    if not cands: continue
    ev,win,o_=max(cands)
    for t in BT:
        if ev>t: BT[t][0]+=1; BT[t][1]+=int(win); BT[t][2]+=(o_-1) if win else -1
MBT=[[t,n,round(w/n,3),round(pl/n,3)] for t,(n,w,pl) in BT.items() if n]
print('market backtest [edge,bets,winrate,roi]',MBT, 'from',pr.d.min())
LINES=defaultdict(dict)
for r in pr[pr.d>=TODAY].itertuples():
    LINES[(r.d,r.k)][r.m]=[float(r.over_line),round(dec(r.over_odds),2),r.over_book,float(r.under_line),round(dec(r.under_odds),2),r.under_book]

# ---- anchor to market
def mkt_mu(mk,line,po):
    lo,hi=0.01,90.0
    for _ in range(40):
        md=(lo+hi)/2
        if 1-cdf(md,K[mk],int(math.floor(line)))<po: lo=md
        else: hi=md
    return md
def fair(o,u):
    a,b=1/o,1/u; return a/(a+b)
H=[]
for r in pr.itertuples():
    q=PRED.get((r.k,r.d))
    if not q or r.over_line!=r.under_line or r.over_line%1==0: continue
    mu,y=q; ix=MK[r.m]
    po=fair(dec(r.over_odds),dec(r.under_odds))
    H.append((r.d,r.m,float(r.over_line),po,mkt_mu(r.m,r.over_line,po),float(mu[ix].sum()),float(y[ix].sum())))
ds=sorted({h[0] for h in H}); split=ds[int(len(ds)*0.6)]
def ll(w,rs):
    t=0
    for d_,m,l,po,mm,mu,y in rs:
        p=1-cdf(w*mu+(1-w)*mm,K[m],int(l)); p=min(.999,max(.001,p))
        t-=math.log(p if y>l else 1-p)
    return t/len(rs)
tr=[h for h in H if h[0]<split]; te=[h for h in H if h[0]>=split]
W=min([i/10 for i in range(11)],key=lambda w:ll(w,tr))
print('blend weight',W,'n',len(tr),len(te),'logloss model/market/blend',ll(1,te),ll(0,te),ll(W,te))
# picks in the 1.30+ range, held-out days
tot=hitn=0; sp=0
for d_,m,l,po,mm,mu,y in te:
    mean_=W*mu+(1-W)*mm; best_=None
    for x in range(0,80):
        ln=x+0.5; p=1-cdf(mean_,K[m],x)
        if 0.93/p>=1.30: best_=(ln,p); break
    if best_ and best_[1]>=0.58: tot+=1; hitn+=y>best_[0]; sp+=best_[1]
ALT=[round(sp/tot,3),round(hitn/tot,3),tot]; print('alt picks pred/real/n',ALT)
for (d_,k_),D_ in LINES.items():
    for m,v in D_.items():
        po=fair(v[1],v[4]) if v[0]==v[3] else None
        v.append(round(mkt_mu(m,v[0],po if po else (fair(v[1],v[4]))),3) if True else None)
# ---- official injury report
from zoneinfo import ZoneInfo
def ensure_pypdf():
    try: import pypdf
    except ImportError: subprocess.run([sys.executable,'-m','pip','install','-q','pypdf'],check=True)
def pdf_words(path):
    import pypdf
    return ' '.join(pg.extract_text() or '' for pg in pypdf.PdfReader(path).pages).split()
def from_nba():
    ensure_pypdf()
    now=dt.datetime.now(ZoneInfo('America/New_York'))
    t=now.replace(minute=now.minute//15*15,second=0,microsecond=0)
    for k in range(120):
        x=t-dt.timedelta(minutes=15*k)
        u=f"https://ak-static.cms.nba.com/referee/injury/Injury-Report_{x:%Y-%m-%d}_{x:%I}_{x:%M}{x:%p}.pdf"
        rc=subprocess.run(['curl','-sSfL','-m','20','-A','Mozilla/5.0','-o',D+'inj.pdf',u],capture_output=True).returncode
        if rc==0: return pdf_words(D+'inj.pdf'),(x.date().isoformat(),x.hour,x.minute),'NBA'
        if rc not in (22,): break   # network blocked or down: stop trying
    return None
def from_feed():
    a=pd.read_csv(D+'attempts.csv'); a=a[(a.status==200)&(a.saved=='yes')]
    def rkey(u):
        x=re.search(r'(\d{4}-\d\d-\d\d)_(\d\d)_(\d\d)([AP]M)',u)
        if not x: return ('',0,0)
        d_,h,m,ap=x.groups(); return (d_,int(h)%12+(12 if ap=='PM' else 0),int(m))
    u=max(a.url,key=rkey); fn=u.split('/')[-1][:-4]
    get(IF+f'text/{rkey(u)[0]}/{fn}.txt','inj.csv')
    return pd.read_csv(D+'inj.csv').text.astype(str).tolist(),rkey(u),'arşiv'
words,ET,SRC=from_nba() or from_feed()
flat=unicodedata.normalize('NFKD',''.join(words)).encode('ascii','ignore').decode().lower()
flat=re.sub(r'[^a-z,]','',flat)
def injury(name):
    parts=name.split(' ')
    first,last=norm(parts[0]),norm(''.join(parts[1:]))
    x=re.search(re.escape(last)+','+re.escape(first)+r'(outfor|out|doubtful|questionable|probable|available)',flat)
    return {'outfor':'Out','out':'Out','doubtful':'Doubtful','questionable':'Questionable','probable':'Probable','available':'Available'}[x.group(1)] if x else None
REPORT=f'{ET[0]} {ET[1]:02d}:{ET[2]:02d} ET ({SRC})'
INJ={}
for g in games:
    for p in g['pl']:
        nmx=S.pl[p[0]][-1]['name']
        if g['us']==ET[0] or day(g['us'])<=day(ET[0])+dt.timedelta(1):
            st=injury(nmx)
        else: st=None
        L_=LINES.get((g['us'],nm(nmx)),{})
        p.extend([st,L_,[]])
    if day(g['us'])<=day(ET[0])+dt.timedelta(1):
        for t in (g['h'],g['a']):
            reg=regulars(t)
            outs={i:m for i,m in reg.items() if injury(S.pl[i][-1]['name']) in ('Out','Doubtful')}
            M_=sum(outs.values())
            for p in g['pl']:
                if p[1]!=t or p[0] in outs: continue
                x=xval(p[0],M_)
                p[3]=[round(float(v),3) for v in adj(np.array(p[3]),x)]
                p[8]=[S.pl[i][-1]['name'] for i in outs]
print('report',REPORT,'listed',sum(1 for g in games for p in g['pl'] if p[6]),'with lines',sum(1 for g in games for p in g['pl'] if p[7]))
# team stats
teams={}
tb=pd.read_csv(D+'team_box_2027.csv',low_memory=False)
tb=tb[tb.season_type.isin([2,3,5])&tb.team_abbreviation.isin(NBA)].sort_values('game_date_time')
for t,x in tb.groupby('team_abbreviation'):
    poss=x.field_goals_attempted-x.offensive_rebounds+x.total_turnovers+0.44*x.free_throws_attempted
    def av(z): return dict(pf=round(z.team_score.mean(),1),pa=round(z.opponent_team_score.mean(),1),w=int((z.team_score>z.opponent_team_score).sum()),l=int((z.team_score<z.opponent_team_score).sum()))
    opp=tb[tb.opponent_team_abbreviation==t]
    teams[t]=dict(name=x.team_display_name.iloc[-1],all=av(x),l5=av(x.tail(5)),home=av(x[x.team_home_away=='home']),away=av(x[x.team_home_away=='away']),
      pace=round(float(poss.mean()),1),reb=round(x.total_rebounds.mean(),1),ast=round(x.assists.mean(),1),tpm=round(x.three_point_field_goals_made.mean(),1),
      orb=round(opp.total_rebounds.mean(),1),oast=round(opp.assists.mean(),1),otpm=round(opp.three_point_field_goals_made.mean(),1),
      last=str(x.game_date.iloc[-1])[:10],form=''.join('G' if r.team_score>r.opponent_team_score else 'M' for r in x.tail(5).itertuples()))
meet=[]
s26=pd.read_csv(D+'team_box_2026.csv',low_memory=False) if False else None
seen=set()
for R in (R26,R27):
    sc={}
for d_ in (p26,p27):
    for r in d_[['game_id','game_date','team_abbreviation','opponent_team_abbreviation','team_score','opponent_team_score','home_away']].drop_duplicates(['game_id','team_abbreviation']).itertuples():
        if r.home_away=='home' and r.team_score==r.team_score: meet.append([str(r.game_date)[:10],r.team_abbreviation,r.opponent_team_abbreviation,int(r.team_score),int(r.opponent_team_score)])
meet.sort()
ids={p[0] for g in games for p in g['pl']}
players={}
allrows=defaultdict(list)
for r in R26+R27:
    if r['id'] in ids: allrows[r['id']].append(r)
for i,L in allrows.items():
    players[i]=dict(n=L[-1]['name'],pos=L[-1]['pos'],log=[[x['date'],x['opp'],x['home'],int(round(x['min']))]+[int(v) for v in x['v']]+[x['season'],int(x['start'])] for x in L])
data=dict(asof=max(dates),games=games,teams=teams,players=players,meet=meet,K={k:round(v,2) for k,v in K.items()},cal=CAL,ntest=len(o),testfrom=cut,mbt=MBT,mate=MATE,W=W,alt=ALT,mbt_from=pr.d.min(),report=REPORT,built=dt.datetime.now(dt.timezone(dt.timedelta(hours=3))).strftime('%d.%m %H:%M'))
json.dump(data,open(os.path.dirname(os.path.abspath(__file__))+'/data.json','w'),separators=(',',':'),ensure_ascii=False)
print(len(games),'games',len(players),'players')
for g in games[:3]:
    print(g['day'],g['time'],g['a'],'@',g['h'],[(players[p[0]]['n'],p[2],p[3][0],p[4]) for p in g['pl'][:4]])
