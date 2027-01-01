import csv, gzip, hashlib, json, math, sys, itertools

from pathlib import Path

import numpy as np

from scipy.stats import binomtest

import select_anchor_gate as gate

import country_aliases as aliases

T=np.array([1,25,200,750,2500])

B,G,V,X=range(4)

C=[0,4,5,6,7,8]

N=[9,10,11,12,13]

Q=[14,15,16,17,18]

CITY=gate.CITY_LEVEL

SEED=261226

def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def norm(c):
    s=(c or '').strip().lower()
    return aliases._ALIAS_TO_CANONICAL.get(s,s) if s not in ('unknown','none','n/a','null','') else ''

def geo(a,b):
    la,lo=np.moveaxis(np.radians(a),-1,0)
    lat,lon=np.moveaxis(np.radians(b),-1,0)
    q=np.sin((lat-la)/2)**2+np.cos(lat)*np.cos(la)*np.sin((lo-lon)/2)**2
    return np.nan_to_num(12742*np.arcsin(np.sqrt(np.clip(q,0,1))),nan=1e6)

class Split:
    def __init__(self,src,tag):
        self.tag=tag
        rows=src['rows']
        self.n=len(rows)
        self.hasQ=tag!='yfcc26k'
        self.i=np.arange(self.n)
        self.cfg=src['rule']['cfg']
        self.tie=np.array([r['tie'] for r in rows])
        self.names=np.array([r.get('named',False) for r in rows])
        self.ids=np.array([r['id'] for r in rows])
        self.group=np.array([r['group'] for r in rows])
        self.fold=np.array([int(x,16)%5 for x in self.group])
        assert self.n==len(set(self.ids))
        self.gt=np.array([r['gt'] for r in rows])
        self.mtx=[[r[k] for k in 'BGVX']+r['C']+r['N']+r.get('Q',[]) for r in rows]
        m=self.mtx
        self.P=np.array([[z[:2] for z in row] for row in m],float)
        self.ok=np.isfinite(self.P).all(2)&(abs(self.P[:,:,0])<=90)&(abs(self.P[:,:,1])<=180)
        self.P[~self.ok]=np.nan
        self.cc=np.array([[norm(z[2]) for z in row] for row in m],dtype=object)
        self.src=np.array([[str(z[4]) for z in row] for row in m],dtype=object)
        self.city=np.isin(self.src,list(CITY))
        self.street=np.isin(self.src,['street_bare','street_country_qualified'])
        self.D=geo(self.P[:,:,None,:],self.P[:,None,:,:])
        self.H=geo(self.P,self.gt[:,None,:])[:,:,None]<=T
        self.A=self.med(C)
        self.M=self.med(N)
        self.mcity=np.any((self.distcols(self.M,N)<1e-6)&self.city[:,N],axis=1)
        self.support=self.supports(self.M,N,750)
        self.con=(self.support>=3)&(self.d(self.A,self.M)>2000)&(self.d(G,self.M)<=750)&self.valid(self.A)
        self.base=self.original()
        self.fallback=self.original(cons=False)
        self.h0=self.hit(self.base)
        target=np.array([src['v3'][str(t)]['acc'] for t in T])
        assert np.allclose(target,self.h0.mean(0)*100,atol=1e-8,rtol=0),(target,self.h0.mean(0))
        self.verify(rows)
    def verify(self,rows):
        # Independent check against the archived implementation, per image, not just totals.
        idx=lambda a,i:tuple(self.P[i,a]) if self.ok[i,a] else None
        for i,r in enumerate(rows):
            b,g,v,x=[idx(j,i) for j in range(4)]
            def med(cols):
                pts=[idx(j,i) for j in cols if self.ok[i,j]]
                return gate.medoid(pts) if pts else None
            a,m=med(C),med(N)
            def dist(p,q): return gate.haversine(*p,*q) if p and q else math.inf
            dd=dict(dAM=dist(a,m) if a and m else -1,dGA=dist(g,a),dVA=dist(v,a),dXA=dist(x,a))
            item=dict(G=g,V=v,X=x,M=m,anchors={'medoid6':a},dist={'medoid6':dd},g_city=r['G'][4] in CITY,
                      dXG=dist(x,g),dGM=dist(g,m),support=sum(dist(m,idx(j,i))<=750 for j in N))
            point=gate.decide(item,self.cfg)[0]
            assert point==idx(self.base[i],i),(self.tag,i,point,idx(self.base[i],i))
    def hit(self,j):return self.H[self.i,j]
    def d(self,j,k):return self.D[self.i,j,k]
    def valid(self,j):return self.ok[self.i,j]
    def distcols(self,j,cols):return self.D[self.i,j][:,cols]
    def supports(self,j,cols,rad): return (self.distcols(j,cols)<=rad).sum(1)
    def med(self,cols):
        # Preserve Python medoid's first-in-order tie breaking, including repeated points.
        def one(i):
            ids=[j for j in cols if self.ok[i,j]]
            if not ids: return cols[0]
            pts=[tuple(self.P[i,j]) for j in ids]
            return ids[pts.index(gate.medoid(pts))]
        return np.array([one(i) for i in self.i])
    def med_var(self,cols,allow):
        dd=self.D[:,cols][:,:,cols]
        ok=self.ok[:,cols]&allow
        val=np.where(ok[:,None,:],dd,0).sum(2)
        return np.asarray(cols)[np.where(ok,val,np.inf).argmin(1)]
    def original(self,anchor=None,cons=True,v=True,x=True,tv=200,tg=500,tb=200):
        a=self.A if anchor is None else anchor
        near=self.d(G,a)
        p=np.where(self.city[:,G]&(near<=tg),G,a)
        if x:p=np.where(self.d(X,a)<=tb,X,p)
        if v:p=np.where(self.d(V,a)<=tv,V,p)
        if x:p=np.where(self.city[:,G]&(self.d(X,G)<=500)&(near>1000)&(self.d(X,a)>1000),X,p)
        if cons:p=np.where((self.support>=3)&(self.d(a,self.M)>2000)&(self.d(G,self.M)<=750),self.M,p)
        return np.where(self.valid(a),p,np.where(self.valid(G),G,self.M))
    def spread(self,a,cols):
        return np.minimum(self.distcols(a,cols),20040).mean(1)

def scale(s,a=None,v=True,x=True,fine=200,rule='redirect',limit=1250,vote=False):
    """The same recipe works with V or X absent. Never use a skipped model's point."""
    a=s.A if a is None else a
    f=s.original(a,cons=False,v=v,x=x)
    # Only relax V3's 200 km cap for street-level outputs with independent spatial support.
    if v and fine>200:
        dv=s.d(V,a)
        backed=(s.d(V,G)<=100)&s.city[:,G] | (s.supports(V,C,100)>=2)
        if x: backed|=(s.d(V,X)<=100)
        if fine==999:
            backed=(s.d(V,G)<=25)&s.city[:,G] | (s.supports(V,C,25)>=2)
            if x:backed|=s.d(V,X)<=25
        allow=(dv>200)&(dv<=fine)&s.street[:,V]&backed
        f=np.where(allow,V,f)
    if rule=='off': return f
    m=s.M
    used=(s.support>=3)&(s.d(a,m)>2000)&(s.d(G,m)<=750)&s.valid(a)
    if rule=='all':return np.where(used,m,f)
    if rule=='city':return np.where(used&s.mcity,m,f)
    if rule=='dedup':
        unique=[]
        for j in N:
            keep=s.valid(j)&(s.d(j,m)<=750)
            if j>N[0]: keep&=(s.distcols(j,list(range(N[0],j))).min(1)>1.)
            unique.append(keep)
        return np.where(used&(np.sum(unique,axis=0)>=3),m,f)
    if rule=='city_med':
        available=s.city[:,N]&s.ok[:,N]
        mc=s.med_var(N,available)
        eligible=((s.distcols(mc,N)<=750)&available).sum(1)>=3
        return np.where(eligible&(s.d(a,mc)>2000)&(s.d(G,mc)<=750)&s.valid(a),mc,f)
    # A country-level center only nominates a region. Prefer observed coordinates in it.
    ctry=s.cc[s.i,m]
    cand=C.copy()
    if x:cand.append(X)
    if v:cand.append(V)
    cand+=[G]+N
    match=(s.cc[:,cand]==ctry[:,None])&(ctry[:,None]!='')
    specific=(s.city[:,cand]|s.street[:,cand]|np.isin(cand,C+[X])[None,:])
    nearby=s.distcols(m,cand)<=limit
    allowed=specific&s.ok[:,cand]&(nearby if rule=='local' else match&nearby)
    # Use one vote per evidence family for scoring, with two spatial scales.
    if vote:
        values=[]
        for j in cand:
            def agreement(rr):
                return ((s.distcols(j,C)<=rr).mean(1)+(s.distcols(j,N)<=rr).mean(1)
                        +(s.d(j,G)<=rr).astype(float)+(s.d(j,V)<=rr if v else 0)+(s.d(j,X)<=rr if x else 0))
            values.append(agreement(25)+agreement(750))
        alt=np.asarray(cand)[np.where(allowed,np.stack(values,axis=1),-1).argmax(1)]
    else:
        priority=[j for j in [V,X,G,B] if j in cand]+C[1:]+N
        order=[cand.index(j) for j in priority]
        alt=np.asarray(priority)[allowed[:,order].argmax(1)]
    ok=allowed.any(1)
    if rule=='keep': back=m
    elif rule=='weak':
        # Only back off to coarse evidence if the anchor is exceptionally weak.
        back=np.where((s.supports(a,C,750)<2)&(s.support>=4),m,f)
    elif rule=='far':
        back=np.where((s.d(a,m)>5000)&(s.support>=4),m,f)
    else:back=f
    alt=np.where(ok,alt,back)
    if rule=='veto':
        used &= (s.supports(a,C,750)<3)
    return np.where(used,np.where(s.mcity,m,alt),f)

def features(s,skip=None,plus=False):
    """No ID, ground truth, absolute location, model score or feature of the held-out branch."""
    out=[]
    cols=[s.A,B,G,s.M]+[j for j in (V,X) if j!=skip]
    if plus:
        cols.extend([s.med(Q),s.med(C+Q)])
        out.append(s.names)
    for j,k in itertools.combinations(cols,2):
        d=s.d(j,k)
        out+=[np.log1p(np.minimum(d,30000)),(s.cc[s.i,j]==s.cc[s.i,k])&(s.cc[s.i,j]!='')]
    for j in cols:
        out.append(s.valid(j))
        for subset in ([C,N,Q] if plus else [C,N]):
            d=s.distcols(j,subset)
            out.extend([(d<=t).sum(1) for t in (25,200,750,2500)])
            out.append(np.log1p(np.minimum(d,20040).mean(1)))
    out.extend([s.city[:,G],s.mcity,s.support,s.con,s.city[:,N].sum(1)])
    if skip!=V:out.extend([s.street[:,V],s.city[:,V],s.src[:,V]=='street_bare'])
    return np.array(out,dtype=np.float32).T.copy()

def summary(s,idx,base=None):
    if base is None:base=s.h0
    h=s.hit(idx)
    delta=h.astype(int)-base
    fix=(delta==1).sum(0); hurt=(delta==-1).sum(0)
    return dict(acc=(h.mean(0)*100).round(6).tolist(),net=delta.sum(0).tolist(),
                pp=(delta.mean(0)*100).round(6).tolist(),macro=float(delta.mean()*100),
                fixes=fix.tolist(),breaks=hurt.tolist(),p=[float(binomtest(int(f),int(f+b)).pvalue) if f+b else 1. for f,b in zip(fix,hurt)])

def uncertainty(delta,grp,seed=SEED):
    rng=np.random.default_rng(seed)
    values,count=np.unique(delta,axis=0,return_counts=True)
    draws=rng.multinomial(len(delta),count/len(delta),size=10000)
    ci=np.percentile(100*draws@values/len(delta),[2.5,97.5],axis=0)
    ret={'ci':ci.round(5).tolist()}
    if grp is not None:
        groups,ix,num=np.unique(grp,return_inverse=True,return_counts=True)
        agg=np.zeros((len(groups),5))
        np.add.at(agg,ix,delta)
        boot=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=5000)
        ret['cluster_ci']=np.percentile(100*(boot@agg)/(boot@num)[:,None],[2.5,97.5],axis=0).round(5).tolist()
    return ret

def variant(s,q,branch=None,no_m=False):
    a=s.med(C+Q) if q else s.A
    return scale(s,a,v=branch!=V,x=branch!=X,fine=500 if q else 999,rule='off' if no_m else 'city')

def before(s,seen):
    # Explicit allowlist. No name probe, N geocodes, future Q samples or 32B.
    cols=C+seen
    center=s.med(cols)
    out=[s.city[:,G],s.street[:,V],s.city[:,V]]
    pts=[s.A,center,B,G,V]+seen
    for j in pts:
        out.append(s.valid(j))
        for r in (25,200,750,2500):
            out.append(s.supports(j,cols,r))
        out.append(np.log1p(s.spread(j,cols)))
    for j,k in itertools.combinations(pts,2):
        out.append(np.log1p(np.minimum(s.d(j,k),30000)))
    return np.array(out,dtype=np.float32).T.copy()
