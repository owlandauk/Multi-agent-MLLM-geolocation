"""Live adapter for the immutable V37 policy. Inputs are purchased prediction records only."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
CAL=HERE/'experiment_notes/2026-12-26/probability_loop/transfer_validation/budget/value/pure7/loop9/calibration'
if not CAL.is_dir():CAL=HERE.parent
sys.path.insert(0,str(CAL))
from locked37 import *
from gaz import place,norm
from archive import center as original_center
from collections import Counter,defaultdict
from functools import lru_cache

def prepare(rows,tie):
    size=len(rows)
    prop=ProposalAgent7B(*(lambda i,key=key:rows[i][key] for key in 'BCG'))
    paid=np.zeros(size,bool)
    def purchase(i):
        if d(agents[i].a,agents[i].g)<2000:return [EMPTY]*5
        paid[i]=True
        return rows[i]['N']
    hierarchy=HierarchyAgent7B(lambda i:rows[i]['V'],purchase)
    agents=[FusionAgent(i,prop,hierarchy) for i in range(size)]
    records=[[r['B'],*r['C'],r['G'],r['V'],EMPTY,*r['N']] for r in rows]
    D=matrix(records)
    selected=np.array([next((j for j,t in enumerate(r.direct) if t is r.a),0) for r in agents])
    city=np.array([r.g[4] in CITY_LEVEL for r in agents])
    acquire_names(agents,True)
    for r in agents:r.decide(False)
    spec=np.array([[p[4] in CITY_LEVEL|STREETS for p in t] for t in records])
    def branch(v,n):
        start=[]
        for i,r in enumerate(agents):
            r.v=rows[i]['V'] if v else EMPTY
            r.names=rows[i]['N'] if n else None
            coord=final_point(r,v,False)
            t=(*r.direct,r.g,r.v,EMPTY,*(r.names or [EMPTY]*5))
            start.append(next((k for k,p in enumerate(t) if xy(p)==coord),0))
        vis=D.copy()
        if not v:vis[:,7,:]=vis[:,:,7]=1.e6
        if not n:vis[:,9:,:]=vis[:,:,9:]=1.e6
        return regional(vis,np.array(start),city,spec[:,7]&v)
    init=np.stack([branch(v,n) for v in (False,True) for n in (False,True)])
    def text(t):
        city=(t[3] or '').lower().strip()
        return bool(city and city!=(t[2] or '').lower() and city!=country(t) and
              not any(a in city for a in ('unknown','not ','unspec','unclear','unident','n/a','undetermin','unavailable','cannot')))
    loc=np.array([[xy(p) or [np.nan]*2 for p in t] for t in records])
    c=np.array([[country(p) for p in t] for t in records])
    co=np.unique(c,return_inverse=True)[1].reshape(c.shape)
    mass=np.array([[r['mass'].get(country(p),0.) for p in t] for r,t in zip(rows,records)])
    b=SimpleNamespace(i=np.arange(size),a=selected,D=D,co=co,P=loc,H=mass,spec=spec,paid=paid,
        tie=np.asarray(tie),vlim=round(.9*size),nlim=int(paid.sum()),init=init,
        text=np.array([[text(p) for p in t] for t in records]),conf=np.array([r['conf'] for r in rows],float),
        street=np.array([r['V'][4] in STREETS for r in rows]))
    return b,records

def c11_priority(rows,b):
    # C11 purchases its own N quota before ranking V.
    prop=ProposalAgent7B(*(lambda i,key=key:rows[i][key] for key in 'BCG'))
    def n(i):return rows[i]['N'] if b.paid[i] else [EMPTY]*5
    hierarchy=HierarchyAgent7B(lambda i:EMPTY,n)
    agents=[FusionAgent(i,prop,hierarchy) for i in b.i]
    nm=acquire_names(agents,True)
    e=First(np.array([[distance(r.a,c) for c in r.direct] for r in agents]),
            np.array([distance(r.a,r.g) for r in agents]),b.spec[:,6],b.a,b.tie)
    q,_=SequentialPlanner(REGIONAL).initial(e,nm)
    return first_stage(b.D[:,:7,:7],b.a,q)

def lookups(b,records):
    gaz=defaultdict(Counter);pairs=defaultdict(Counter)
    for row in records:
        g=row[6]
        if place(g[3]) and country(g) and g[4] in CITY_LEVEL and xy(g):
            gaz[place(g[3]),country(g)][xy(g)]+=1
        for p in row[:6]:
            if place(p[3]) and country(p) and xy(p):pairs[place(p[3]),country(p)][xy(p)]+=1
    def resolve(p,ref,n):
        if not xy(p):return (np.nan,np.nan)
        item=ref[place(p[3]),country(p)]
        if not item:return (np.nan,np.nan)
        best=item.most_common(1)[0][0]
        cnt=sum(q for pos,q in item.items() if haversine(*best,*pos)<100)
        return best if cnt>=max(n,.8*sum(item.values())) else (np.nan,np.nan)
    def positions(ref,n):
        x=np.full((len(b.i),14,2),np.nan)
        x[:,:6]=[[resolve(p,ref,n) for p in row[:6]] for row in records]
        return x
    names=np.array([[place(p[3]) if place(p[3])!=norm(country(p)) else '' for p in r] for r in records])
    initial=names.copy();initial[:,6:]=''
    return names,(SimpleNamespace(named=initial),positions(gaz,1),positions(pairs,5))

def terminal(b,records,lex=None):
    names,inputs=lookups(b,records)
    def view(a):
        return visible(b,np.full(len(b.i),bool(a//2)),np.full(len(b.i),bool(a%2)))
    bank=restore(b,np.stack([final(b,view(a)) for a in range(4)]))
    t=revise_table(b,bank)
    for a in range(4):
        s=view(a)
        j=corroborate17(s,t[a],names)
        j=lexical(s,j,names)
        j=smooth21(b,s,j)
        j=distinct28(s,j,names)
        t[a]=refine(b,s,j,inputs)
        if lex is not None:t[a]=correct37(b,s,t[a],inputs,lex)
    return t,inputs

def priority(b,records):
    file=CAL/'live37/response_bank.npz'
    with np.load(file) as h:
        p,u=freqbank(h['pre'],h['z'],h['utility'],pre(b))
    post=updated(b,p)
    t,_=terminal(b,records)
    names,_=lookups(b,records)
    q,now,n=route35(b,t,post,u,neighbors32(b,names))
    return {'full':q,'myopic':now,'simple':immediate(b,True,True)+5*first_wave(b)}

def select_v(b,scores):
    v=take(scores,b.i>=0,b.tie,b.vlim)
    assert np.all(v[first_wave(b)])
    return v

def select_n(b,v):
    # The N value is a function only of initial observations and purchased V.
    base=b.D[b.i,b.a,6]
    skip=1/(1+(2000/np.maximum(base,1))**2)+.25*(b.D[b.i,b.a,:6]>2500).sum(1)/6*(~(b.spec[:,6]&b.text[:,6]))
    decision=np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    score=np.where(v,skip*decision[obs(b)],skip)
    return take(score,b.i>=0,b.tie,b.nlim)
