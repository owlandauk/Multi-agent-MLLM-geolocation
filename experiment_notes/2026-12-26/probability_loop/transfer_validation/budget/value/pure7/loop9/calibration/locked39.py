"""Recover a local V candidate from the paid coarse hierarchy response."""
from locked37 import *
from places39 import read39,LOOK39
F39=DATA/'locked39'
def ver39():
    h=hashlib.sha256(ver37().encode())
    for module in ['places39','locked39']:h.update(Path(__file__).with_name(module+'.py').read_bytes())
    for ds in ALL[:3]:h.update((LOOK39/(ds+'.npz')).read_bytes())
    return h.hexdigest()
def scoring39(ds):
    b=scoring37(ds)
    on=np.ones(len(b.i),bool)
    pts,_,_=read39(ds,b,visible(b,on,~on))
    b.hit=np.concatenate([b.hit,(geo(pts[:,:1],b.gt[:,None])[:,:,None]<=RADII).astype(np.int8)],1)
    return b
def revision39(b,s,old,inputs,g,pts,wt,sl=True,dst=True):
    i,D=s.i,s.D
    k=np.where(old>=20,old-20,np.where(old>=14,old-14,old))
    valid=layers(s)[4]
    active=s.v&~s.spec[:,7]&(wt.sum(1)>0)
    pos=np.where(valid[:,:,None],b.P,np.nan)
    point=points37(b,inputs,g)[i,old]
    finish,m,f,mat,z,oldx=terms(s,sl,dst)
    d=geo(pos[:,:,None],pts[:,None])
    support=((d<=200)*wt[:,None]).sum(2)
    delta=4*support
    j=finish(f+delta,m+.5*delta)
    scope=(D[i,j,k]>200)&(D[i,j,k]<=2500)&(D[i,j,oldx]>200)&active
    changed=np.where(scope,j,old)
    before=geo(point[:,None],pos)
    after=d[:,:,0]
    def gain(r):return (after<=r).sum(1)-(before<=r).sum(1)
    def safe(r):return ~((before<=r)&(after>r)).any(1)
    shift=geo(point,pts[:,0])
    close=active&(shift>25)&(shift<=200)&(gain(200)>0)&safe(750)&safe(2500)
    extra=active&(shift>200)&(shift<=750)&~s.text[i,k]
    return np.where((close|extra)&safe(2500),27,changed)
def arms39(ds):
    b=cohort7(ds)
    inputs=lookup15(ds,b)
    empty=np.zeros(len(b.i),bool)
    lookup=access37(ds,b,visible(b,empty,empty)).places
    assert np.isnan(lookup[:,7:]).all()
    fixed={};dynamic={}
    with np.load(F37/ds/'arms.npz') as z:
        assert str(z['model'])==ver37()
        for key in ('five','C11'):fixed[key]=z['q'+key],z['t'+key]
        for sl,dst in product([0,1],repeat=2):
            tag=str(sl)+str(dst)
            raw=z['t'+tag+'1']
            t=raw.copy()
            for a in (2,3):
                s=visible(b,np.full(len(b.i),bool(a//2)),np.full(len(b.i),bool(a%2)))
                pts,wt,_=read39(ds,b,s)
                t[a]=revision39(b,s,raw[a],inputs,lookup,pts,wt,sl,dst)
            for key in (tag+'1',tag+'0'):
                dynamic[key]=z['q'+key],z['n'+key],t
            if sl*dst:
                fixed['local']=z['qlocal'],t
                for key in ('onlyplan','onlynow','onlysimple','simple'):
                    dynamic[key]=z['q'+key],z['n'+key],t if key=='simple' else z['tC11']
                dynamic['previous']=z['q111'],z['n111'],raw
    return fixed,dynamic
def export39(ds,folder,arms,model):
    b=cohort7(ds)
    fixed,dynamic=arms(ds)
    pack=dict(fkeys=list(fixed),dkeys=list(dynamic),digest=digest(),model=model)
    for k,(q,t) in fixed.items():pack['q'+k]=q;pack['t'+k]=t
    for k,(q,r,t) in dynamic.items():
        pack['q'+k]=q;pack['n'+k]=r;pack['t'+k]=t
        m=routes(b,q,r)
        assert np.all(m[first_wave(b)]>=2) and (m//2).sum()==b.vlim and (m%2).sum()==b.nlim
        sel=t[m,b.i]
        assert not np.any((sel==8)|((sel==7)&(m<2))|((sel>=9)&(sel<14)&(m%2==0)))
        assert np.all((sel>=0)&(sel<28)) and np.all(m[sel==27]>=2)
        assert not np.any(t[:2]==27)
    (folder/ds).mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/ds/'arms.npz',**pack)
    boot.DEST=folder
    boot.run(ds)


def run39(ds):
    old=boot.load7
    try:
        boot.load7=scoring39
        export39(ds,F39,arms39,ver39())
    finally:boot.load7=old
    with np.load(F37/ds/'boot.npz') as f:y=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    with np.load(F39/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    assert np.array_equal(y['111'],z['previous'])
    b=cohort7(ds)
    print(ds,'change',np.rint((z['111'][0]-z['previous'][0])*len(b.i)/100).astype(int))
    results9(ds,F39)
if __name__=='__main__':
    print(ver39(),flush=True)
    for ds in sys.argv[1:]:run39(ds)
