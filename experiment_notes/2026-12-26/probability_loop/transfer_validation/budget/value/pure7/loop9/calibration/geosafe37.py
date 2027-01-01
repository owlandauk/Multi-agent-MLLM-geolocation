from measure37 import *
def rules37(b,s,k,actual,g,inputs):
    i,D=s.i,s.D
    pts=g.places[i,k]
    raw=b.P[i,k].copy()
    snap=actual>=14
    raw[snap]=inputs[1][i[snap],k[snap]]
    shift=geo(raw,pts)
    valid=layers(s)[4]
    target=geo(pts[:,None],np.where(valid[:,:,None],b.P,np.nan))
    prior=geo(raw[:,None],np.where(valid[:,:,None],b.P,np.nan))
    def diff(r):return (target<=r).sum(1)-(prior<=r).sum(1)
    def loss(r):return ((target>r)&(prior<=r)&valid).any(1)
    def drop(r):return ((target>r)&(prior<=r)&valid&(np.arange(14)!=k[:,None])).any(1)
    near=~loss(2500);mid=~drop(750)
    strong=s.spec[:,7]&(D[i,k,7]<200)
    v=(target[:,7]<200)&s.spec[:,7]
    repeated=(target[:,:6]<200).sum(1)
    out={}
    for tag,use in [('G',(k==6)&(shift>25)&(shift<=200)),('local',(k<6)&(shift>25)&(shift<=200)),
                    ('near',(k<6)&(shift>200)&(shift<=750)),('mid',(k<6)&(shift>750)&(shift<=2500))]:
        for label,rule in [('all',i>=0),('safe',near),('preserve',near&mid),('city',near&(diff(200)>=0)),
                           ('near',near&(diff(750)>=0)),('weak',near&~strong),('raw',~snap&near),('together',near&(repeated>0)),('v',v),
                           ('unpaid',~s.n&near),('weakraw',near&~strong&(diff(750)>=0)),('exclusive',near&(repeated==0))]:
            out[tag,label]=use&rule
    return out,pts
def measure():
    rows=[]
    for j,(b,s,k,w,h,inputs) in enumerate(cases37()):
        g=access37(DEV[min(j,2)],b,s)
        actual=refine(b,s,k,inputs)
        choices,a=rules37(b,s,k,actual,g,inputs)
        d=(geo(a,b.gt)[:,None]<=RADII)-h[s.i,k]
        rows.append({key:d[ok].sum(0) for key,ok in choices.items()})
    return {key:np.stack([r[key] for r in rows]) for key in rows[0]}
if __name__=='__main__':
    y=measure()
    for k,v in y.items():
        if k[1] in ('all','preserve','near','exclusive','weakraw') or v[2].sum()>=10:print(k,v[:2].sum(1),v[2],v[3:].sum(0))
