from bias import *
from gaz import geoinfo,geo
def lookup(b,s,a):
    valid=(np.isfinite(a.pts[:,:,0]))&s.v[:,None]
    pts=np.where(valid[:,:,None],a.pts,np.nan)
    dist=geo(np.where(s.ok[:,:,None],b.P,np.nan)[:,:,None],pts[:,None])
    dist=np.nan_to_num(dist,nan=1.e6)
    return valid,dist

def test(b,s,a):
    finish,m,f,mat,z,k=terms(s)
    valid,dist=lookup(b,s,a)
    i=s.i
    old=b.hit[i,k]
    out={}
    for j in [0,1,2]:
        fit=valid[:,j]&~s.spec[:,7]
        d=dist[:,:,j]
        hp=(geo(a.pts[:,j],b.gt)[:,None]<=RADII).astype(int)
        diff=hp-old
        for tag,w in [('coarse',fit),('noncity',fit&~s.spec[i,k]),('same',fit&(d[i,k]<=750)),('vote',fit&((d[:,:6]<200).sum(1)>=1)),('near',fit&(d[i,k]<=200))]:
            out[str(j)+tag]=diff[w].sum(0)
        if j==2:continue
        for t in (1,2,4):
            support=sum(1/(1+(d/r)**2) for r in (200,750,2500))*fit[:,None]
            candidate=finish(f+t*support,m+t*support)
            out['push'+str(j)+str(t)]=score(b,candidate,k)
    for t in [1,2,4]:
        for tag,w in [('either',a.alts[:,:,0]),('primary',a.alts[:,:,1])]:
            sup=s.v[:,None]*s.ok*w
            near=((s.D<2500)*sup[:,None]).max(2)
            out[tag+str(t)]=score(b,finish(f+t*near),k)
            out[tag+'self'+str(t)]=score(b,finish(f+t*sup),k)
    return out

if __name__=='__main__':
    data=[]
    for name in DEV:
        b=cohort7(name)
        s=visible(b);a=geoinfo(name)
        print(name,(np.isfinite(a.pts[:,:,0])&(s.v&~s.spec[:,7])[:,None]).sum(0))
        data.append(test(b,s,a))
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})
