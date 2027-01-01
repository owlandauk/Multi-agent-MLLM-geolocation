from locked39 import *
from copy import deepcopy
def check39(ds):
    src=cohort7(ds)
    b=scoring39(ds)
    with np.load(F39/ds/'arms.npz') as z:
        assert str(z['model'])==ver39()
        q,n=z['q111'],z['n111']
        m=routes(b,q,n)
        actual=z['t111'][m,b.i]
        previous=z['tprevious'][m,b.i]
    with np.load(F37/ds/'arms.npz') as z:
        assert str(z['model'])==ver37()
        assert np.array_equal(previous,z['t111'][m,b.i])
        pilot_table=z['tprevious'].copy()
        frozen=pilot_table[m,b.i]
    with np.load(F35/ds/'arms.npz') as z:
        assert str(z['model'])==ver35()
        assert np.array_equal(q,z['q111']) and np.array_equal(n,z['n111'])
        assert np.array_equal(pilot_table,z['t111'])
    with np.load(F13/ds/'arms.npz') as z:
        assert str(z['model'])==ver13()
        k=z['t111'][m,b.i]
    x=deepcopy(src)
    x.gt=x.hit=x.med=x.ref=x.seven=x.q=None
    hidden=np.zeros_like(x.spec)
    hidden[m<2,7]=True;hidden[m%2==0,9:]=True
    x.D[hidden[:,None,:]|hidden[:,:,None]]=-123
    x.H[hidden]=0;x.H[m<2]=0
    x.co[hidden]=0;x.spec[hidden]=~x.spec[hidden]
    x.street[m<2]=~x.street[m<2]
    x.text[hidden]=~x.text[hidden];x.conf[m<2]=999
    x.P[hidden]=999
    p,u,_=forecast(ds)
    def replay(y):
        t=pilot_table.copy()
        pilot=first_wave(y)
        t[1::2]=-123
        t[:,~pilot]=-123
        cache=neighbors32(y,geoinfo(ds).named[:,:6])
        return route35(y,t,updated(y,p),u,cache)
    qa,_,na=replay(x)
    assert np.array_equal(q,qa) and np.array_equal(m,routes(x,qa,na))
    y=deepcopy(x)
    unseen=~first_wave(y)
    y.spec[unseen,7]=~y.spec[unseen,7]
    y.text[unseen,7]=~y.text[unseen,7]
    y.D[unseen,7,:]=y.D[unseen,:,7]=-1
    y.conf[unseen]=999
    assert np.array_equal(q,replay(y)[0])
    inputs=lookup15(ds,x)
    s=visible(x,m>=2,m%2==1)
    names=geoinfo(ds).named.copy();names[hidden]='concealed'
    j=smooth21(x,s,lexical(s,corroborate17(s,k,names),names))
    j=distinct28(s,j,names)
    result=refine(x,s,j,inputs)
    assert np.array_equal(result,frozen)
    empty=np.zeros_like(m,dtype=bool)
    lex=access37(ds,x,visible(x,empty,empty)).places
    assert np.isnan(lex[:,7:]).all()
    assert np.array_equal(correct37(x,s,result,inputs,lex),previous)
    pts,wt,_=read39(ds,x,s)
    assert np.isnan(pts[~s.v]).all() and (wt[~s.v]==0).all()
    assert np.all(s.v[actual==27])
    pts[~s.v]=0;wt[~s.v]=1
    assert np.array_equal(revision39(x,s,previous,inputs,lex,pts,wt),actual)
    points=np.concatenate([points37(x,inputs,lex),pts[:,:1]],1)[x.i,actual]
    assert np.all(np.isfinite(points[actual>=20]))
    assert np.all(j[previous>=20]==previous[previous>=20]-20)
    old=points37(x,inputs,lex)[x.i,frozen]
    dist=geo(old,points)
    assert np.all((dist[(actual>=20)&(actual<27)]>25)&(dist[(actual>=20)&(actual<27)]<=750))
    valid=geo(points,b.gt)[:,None]<=RADII
    assert np.array_equal(valid,b.hit[b.i,actual])
    print(ds,'passed; changed',np.sum(previous!=actual),np.round(valid.mean(0)*100,3),flush=True)
if __name__=='__main__':
    for ds in ALL:check39(ds)
