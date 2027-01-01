"""Online stopping certificates. All decisions take a prefix, never the missing samples."""
from fusion import *

def intervals(s,known,m,targets):
    # For any seen valid y and the final medoid z, d(z,y) <= R_y (proof in notes).
    n=s.ok[:,known].sum(1)
    d=np.where(s.ok[:,known][:,None,:],s.D[:,known][:,:,known],np.inf)
    d.sort(axis=2)
    k=np.arange(1,len(known)+1)
    den=2*k[None,:]-n[:,None]-m
    R=(2*d.cumsum(2)/np.where(den>0,den,np.inf)[:,None,:])
    R=np.where((den>0)[:,None,:]&s.ok[:,known][:,:,None],R,np.inf).min(2)
    out={}
    for j in targets:
        dist=s.D[:,known,j] if isinstance(j,int) else s.D[s.i,j][:,known]
        low=(dist-R).max(1)-1e-5
        high=(dist+R).min(1)+1e-5
        out_id=j if isinstance(j,int) else 'M'
        out[out_id]=low,high
    return out

def decide(s,known,left,use_x,city,vanilla=False):
    # V3 far override and consensus may precede local refinements.
    d=intervals(s,known,left,[V,G,X,s.M])
    gv=(s.d(V,G)<=100)&s.city[:,G]
    if use_x:gv|=s.d(V,X)<=100
    # In vanilla mode this expression must not read any unrevealed C.
    if vanilla:r=200.
    else:
        assert set(C).issubset(known)
        r=np.where(s.street[:,V]&(gv|(s.supports(V,C,100)>=2)),500.,200.)
    p=np.full(s.n,-1,int)
    useg=s.city[:,G]&(d[G][1]<500)
    usev=(d[V][1]<r)
    rejectv=(d[V][0]>r)|~s.valid(V)
    if use_x:
        nearx=d[X][1]<200
        rejectx=(d[X][0]>200)|~s.valid(X)
        p[useg&rejectv&rejectx]=G
        p[nearx&rejectv]=X
        p[usev]=V
        can_far=s.city[:,G]&(s.d(G,X)<=500)
        maybe=can_far&(d[X][1]>1000)&(d[G][1]>1000)
        sure=can_far&(d[X][0]>1000)&(d[G][0]>1000)
        p[maybe]=-1
        # scale() applies the expanded V rule AFTER the far X override.
        # Claim X only if the possible V interval excludes (200, 500].
        p[sure&((r==200)|(d[V][1]<200)|(d[V][0]>500))]=X
    else:
        p[useg&rejectv]=G
        p[usev]=V
    if city or vanilla:
        can=(s.support>=3)&(s.d(G,s.M)<=750)
        if not vanilla:can&=s.mcity
        p[can&(d['M'][1]>2000)]=-1
        yes=can&(d['M'][0]>2000)
        p[yes]=s.M[yes]
    p[~s.ok[:,known].any(1)]=-1
    return p

def cert(s,start,extra,use_x,city,vanilla=False):
    a=medfast(s,start+extra)
    full=s.original(a,x=use_x) if vanilla else scale(s,a,x=use_x,rule='city' if city else 'off',fine=500)
    stop=np.full(s.n,len(extra))
    ans=np.full(s.n,-1)
    for i in range(len(extra)):
        with np.errstate(invalid='ignore'):
            v=decide(s,start+extra[:i],len(extra)-i,use_x,city,vanilla)
        assert np.all((v==-1)|(v==full))
        choose=(v!=-1)&(ans==-1)
        ans[choose]=v[choose]
        stop[choose]=i
    ans[ans<0]=full[ans<0]
    assert np.array_equal(ans,full)
    return ans,stop

def certification(s):
    out={}
    options={'V3':([B],C[1:],True,True,True),'7B_gate':([B],C[1:],False,True,True)}
    if s.hasQ:
        options.update(mixed_city=(C,Q,True,True),mixed_noX=(C,Q,False,True),
                       mixed_lean=(C,Q,False,False),T0_lean=(C+[Q0],Q,False,False))
    for k,args in options.items():
        p,t=cert(s,*args)
        r=summary(s,p)
        r.update(stops=np.bincount(t,minlength=6).tolist(),saved=int((5-t).sum()),
                 saved_pct=float((5-t).mean()*20),calls=float(t.mean()),
                 batched_03_5=int(np.where(t==0,5,np.where(t<=3,2,0)).sum()),
                 images=s.n,changed=0)
        out[k]=r
    return out

