"""Offline replay of fixed archived predictions. No network, model calls or geocoding."""
import argparse, csv, gzip, hashlib, json, math, sys, itertools
from functools import lru_cache
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'cvhci/geo_pipeline'))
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
def codehash(): return sha(__file__)+':'+sha(gate.__file__)+':'+sha(aliases.__file__)
def norm(c):
    s=(c or '').strip().lower()
    return aliases._ALIAS_TO_CANONICAL.get(s,s) if s not in ('unknown','none','n/a','null','') else ''
def geo(a,b):
    la,lo=np.moveaxis(np.radians(a),-1,0)
    lat,lon=np.moveaxis(np.radians(b),-1,0)
    q=np.sin((lat-la)/2)**2+np.cos(lat)*np.cos(la)*np.sin((lo-lon)/2)**2
    return np.nan_to_num(12742*np.arcsin(np.sqrt(np.clip(q,0,1))),nan=1e6)
def tiehash(s):return int(hashlib.sha256(s.encode()).hexdigest(),16)
def pick(a,idx):return a[np.arange(len(idx)),idx]
def score(d): return min(d),sum(d)
def mask_top(values,frac,tie):
    n=len(values)
    mask=np.zeros(n,bool)
    mask[np.lexsort((tie,-np.asarray(values,dtype=float)))[:round(frac*n)]]=True
    return mask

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


def catalog(s):
    out={'V3':s.base,'Medoid6':s.A,'Descent':np.full(s.n,V),'NoConsensus':s.fallback,
         'No32':s.original(x=False),'NoDescent':s.original(v=False)}
    for name in ['city','dedup','city_med','redirect','local','weak','keep','far','veto']:
        out['S_'+name]=scale(s,rule=name)
    for fine in (500,999):
        out['Fine_'+str(fine)]=scale(s,fine=fine,rule='all')
        out['S_city_'+str(fine)]=scale(s,fine=fine,rule='city')
    for rule,limit,vote in itertools.product(['redirect','local','weak','keep','far','veto'],[750,2000],[False,True]):
        out[f'S_{rule}_{limit}_{int(vote)}']=scale(s,rule=rule,limit=limit,vote=vote)
    for t in (50,100,500,1000):
        out[f'V3_V{t}']=s.original(tv=t)
    if s.hasQ:
        qm=s.med(Q)
        cm=s.med(C+Q)
        out['Q_M5']=qm
        out['Q_V3']=s.original(qm)
        out['Q_mix']=s.original(cm)
        for k,a in [('Q5',qm),('Mix',cm)]:
            for rule in ['off','city','weak','redirect','keep']:
                out[f'Q_{k}_{rule}']=scale(s,a,rule=rule)
                out[f'Q_{k}_{rule}_fine']=scale(s,a,rule=rule,fine=500)
        # Single answer: prefer Q3 for coarse conflicts, only when spatially supported.
        for rad in (200,750,2500):
            for minq in (2,3):
                take=(s.supports(qm,Q,750)>=minq)&(s.d(qm,s.A)>rad)
                hybrid=np.where(take,qm,s.A)
                out[f'Q_switch_{rad}_{minq}']=scale(s,hybrid,rule='redirect',fine=500)
    return out


def adaptive(s,k):
    cols=Q if k=='Q' else C[1:]
    m3=s.med(cols[:3]); m4=s.med(cols[:4]); m5=s.med(cols)
    # Keep B for the standard V3 replay. Q3 is a distinct additional source.
    def anchor(n):
        return s.med(C+Q[:n]) if k=='Q' else s.med(C[:n+1])
    a3,a4,a5=map(anchor,(3,4,5))
    spread=s.spread(m3,cols[:3])
    out={}; cnt={}
    for name,mask in [('N3',np.zeros(s.n,bool)),('N4',None),('N5',np.ones(s.n,bool)),
                      ('dispersed',mask_top(spread,.5,s.tie)),('random',mask_top(np.zeros(s.n),.5,s.tie)),
                      ('low25',s.supports(m3,cols[:3],25)<2),('low200',s.supports(m3,cols[:3],200)<2),
                      ('low750',s.supports(m3,cols[:3],750)<2)]:
        a=a4 if mask is None else np.where(mask,a5,a3)
        p=m4 if mask is None else np.where(mask,m5,m3)
        for stem,j in [('V3',s.original(a)),('Direct',p)]:
            key=f'{k}_sample_{stem}_{name}'
            out[key]=j
            cnt[key]=4. if mask is None else 3+2*mask.mean()
    return out,cnt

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


def fit_predict(dev,test,plus,skip,y,oof):
    x=features(dev,skip,plus)
    z=features(test,skip,plus)
    pred=np.zeros((test.n,y.shape[1]))
    for fold in (range(5) if oof else [-1]):
        train=(dev.fold!=fold)
        valid=(test.fold==fold if oof else np.ones(test.n,bool))
        assert not oof or not set(dev.group[train])&set(test.group[valid])
        model=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=24,max_features=.65,n_jobs=2,random_state=SEED)
        model.fit(x[train],y[train])
        pred[valid]=model.predict(z[valid])
    return pred


def expected(dev,s,plus,oof):
    # Pre-call net value. Costs here are ONE opportunity for the named branch.
    # Both potential final answers are constructed with/without this branch.
    out={}; stat={}; prefix='Q_' if plus else ''
    def pair(z,j):
        a=z.med(C+Q) if plus else z.A
        return (scale(z,a,v=j!=V,x=j!=X,rule='redirect',fine=500),
                scale(z,a,rule='redirect',fine=500))
    for j,branch in [(V,'V'),(X,'X')]:
        lo,hi=pair(dev,j)
        y=dev.hit(hi).astype(float)-dev.hit(lo)
        pred=fit_predict(dev,s,plus,j,y,oof)
        low,full=pair(s,j)
        tag=prefix+'EG_'+branch+'_'
        out[tag+'none']=low
        out[tag+'full']=full
        stat[tag+'none']=dict(calls=0)
        stat[tag+'full']=dict(calls=s.n)
        gain=pred.mean(1)
        uncertainty=s.spread(s.A,C)
        random=np.zeros(s.n)
        for key,rk in [('net',gain),('random',random),('uncertain',uncertainty),
                       ('fine',pred[:,:2].mean(1)),('coarse',pred[:,2:].mean(1))]:
            for budget in (25,50,75):
                mask=mask_top(rk,budget/100,s.tie)
                out[tag+key+str(budget)]=np.where(mask,full,low)
                stat[tag+key+str(budget)]=dict(calls=int(mask.sum()))
        for c in (0.,.005,.02):
            mask=gain>c
            out[tag+'stop'+str(c)]=np.where(mask,full,low)
            stat[tag+'stop'+str(c)]=dict(calls=int(mask.sum()))
        # Nullable 32B decision for the existing gate via cheap signals only.
    return out,stat


def rerank(dev,s,plus,oof):
    """Post-call calibration is not a reduction in invocation cost."""
    def alternatives(t):
        options=[t.A,np.full(t.n,V),np.full(t.n,X),np.full(t.n,G),t.fallback,
                 scale(t,rule='redirect',fine=500),t.M,np.full(t.n,B)]
        if plus:
            q=t.med(Q)
            mix=t.med(C+Q)
            options.extend([q,mix,t.original(q),scale(t,mix,rule='redirect',fine=500)])
        return np.stack(options,axis=1)
    opts=alternatives(dev)
    y=(dev.H[dev.i[:,None],opts].astype(float)-dev.h0[:,None,:]).reshape(dev.n,-1)
    opt=alternatives(s)
    pred=fit_predict(dev,s,plus,None,y,oof).reshape(s.n,opt.shape[1],5)
    valid=s.ok[s.i[:,None],opt]
    out={}
    for pen in (0,.25,1):
        for weight in (1,2,4):
            w=np.array([weight,weight,1,1,1])
            score=np.average(pred,axis=2,weights=w)+pen*np.minimum(pred.min(2),0)
            score[~valid]=-1000
            k=score.argmax(1)
            for margin in (0,.01,.03):
                name=('Q_' if plus else '')+f'post_{pen}_{weight}_{margin}'
                out[name]=np.where(pick(score,k)>margin,pick(opt,k),s.base)
    return out


def name_router(s):
    # Use the dev-frozen V and X policies from the last experiment with budgets matched.
    q=s.med(Q)
    spread=s.spread(q,Q)
    out={}
    for j,key in [(V,'V'),(X,'X')]:
        for label,signal in [('named',s.names),('spread',spread),('random',np.zeros(s.n))]:
            m=mask_top(signal,.5,s.tie)
            out[f'Q_prompt_{key}_{label}']=np.where(m&(s.d(q,j)<=1000),j,q)
    return out


def expected_compare(s,a,b,choice):
    low=s.hit(a).astype(int); full=s.hit(b).astype(int)
    k=choice['calls']
    fraction=k/s.n
    expected=low+fraction*(full-low)
    return dict(random_acc=(100*expected.mean(0)).round(6).tolist(),k=k)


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


def evaluate(dev,s,oof):
    out=catalog(s); costs={}; counts={}
    for key in ['C','Q'] if s.hasQ else ['C']:
        plus=key=='Q'
        sm,ct=adaptive(s,key)
        out.update(sm); counts.update(ct)
        eg,st=expected(dev,s,plus,oof)
        out.update(eg); costs.update(st)
        out.update(rerank(dev,s,plus,oof))
    if s.hasQ:out.update(name_router(s))
    results={k:summary(s,j) for k,j in out.items()}
    for key,value in counts.items():results[key]['samples']=value
    for key,value in costs.items():
        name=key.split('_')[:3 if key.startswith('Q_') else 2]
        prefix='_'.join(name)+'_'
        ref=expected_compare(s,out[prefix+'none'],out[prefix+'full'],value)
        val=results[key]
        val['budget']=ref
        val['vs_random_macro_pp']=float(np.mean(np.array(val['acc'])-ref['random_acc']))
        val['vs_full']=summary(s,out[key],s.hit(out[prefix+'full']))
    return out,results

def select(results):
    groups={'scale':'S_','refine':'Fine_','EG_V':'EG_V_','EG_X':'EG_X_','post':'post_',
            'plus_rule':('Q_Q5_','Q_Mix_','Q_mix','Q_V3','Q_switch_'),
            'plus_EG_V':'Q_EG_V_','plus_EG_X':'Q_EG_X_','plus_post':'Q_post_'}
    selected={}
    for name,prefix in groups.items():
        keys=[k for k in results if k.startswith(prefix)]
        if 'EG_' in name:keys=[k for k in keys if any(w in k for w in ['net','stop','full'])]
        selected[name]=max(keys,key=lambda k:score(results[k]['net']))
    return selected


def export(tag,s,out,results,sel):
    keys=set(sel.values()) | {'V3','S_city','S_redirect','S_weak','S_keep','S_dedup','S_city_med','NoConsensus',
        'EG_V_net50','EG_X_net50','EG_V_full','EG_X_full','Q_EG_X_net50','Q_EG_V_net50','Q_mix','Q_V3'}
    for k in sorted(keys&out.keys()):
        delta=s.hit(out[k]).astype(int)-s.h0
        results[k].update(uncertainty(delta,s.group if tag=='im2gps3k' else None))
    dest=Path(tag+'.json')
    dest.write_text(json.dumps(dict(n=s.n,primary=sel,results=results),allow_nan=False))
    with open(tag+'.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['method',*['acc'+str(t) for t in T],*['delta_pp'+str(t) for t in T],
                        *['net_hits'+str(t) for t in T],*['mcnemar'+str(t) for t in T],
                        'macro_pp','branch_calls','mean_samples','selected_on_dev'])
        for k,r in results.items():
            writer.writerow([k,*r['acc'],*r['pp'],*r['net'],*r['p'],r['macro'],r.get('budget',{}).get('k',''),r.get('samples',''),int(k in keys and k in sel.values())])
    print(tag,s.n,len(results),'policies',flush=True)
    for k,v in sel.items():
        if v in results:print(k,v,results[v]['net'],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['dev','apply'])
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    data=json.load(gzip.open(args.archive))
    lock=Path('freeze.json')
    config=dict(code=codehash(),inputs={k:v['hashes'] for k,v in data.items()},seed=SEED,
               selection='maximize worst dev net hits, then sum, 5-fold photographer OOF for learned models')
    dev=Split(data['im2gps3k'],'im2gps3k')
    if args.stage=='dev':
        out,results=evaluate(dev,dev,True)
        sel=select(results)
        config['selected']=sel
        if lock.exists():assert config==json.loads(lock.read_text())
        else:lock.write_text(json.dumps(config,indent=2))
        export('im2gps3k',dev,out,results,sel)
    else:
        saved=json.loads(lock.read_text())
        sel=saved.pop('selected')
        assert saved==config
        for tag in ('yfcc4k','yfcc26k'):
            s=Split(data[tag],tag)
            out,results=evaluate(dev,s,False)
            export(tag,s,out,results,sel)
            del s,out,results
if __name__=='__main__':main()
