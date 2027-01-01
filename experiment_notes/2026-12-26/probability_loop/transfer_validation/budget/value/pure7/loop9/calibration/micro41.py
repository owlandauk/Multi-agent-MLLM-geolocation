"""One spherical endpoint balancing wide coverage for weakly supported predictions."""
from trials38 import *
from sphere import distance3,embed
def proposals41(b,s,old,inputs,g):
    valid=layers(s)[4]
    i=s.i
    base=points37(b,inputs,g)[i,old]
    xyz=embed(np.where(valid[:,:,None],b.P,np.nan))
    origin=embed(base)
    before=distance3(origin[:,None],xyz)
    diff=xyz-(xyz*origin[:,None]).sum(2,keepdims=True)*origin[:,None]
    direction=np.nan_to_num(diff/np.linalg.norm(diff,axis=2,keepdims=True).clip(1.e-10))
    return origin,before,direction,xyz
def trials41(b,s,k,w,inputs,g,old):
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    origin,d,unit,xyz=proposals41(b,s,old,inputs,g)
    # Restrict to points whose geodesic distance is just outside the active threshold.
    for r,levels in [(200,[10,20,24,40])]:
        for step in levels:
            candidate=(d>r)&(d<r+step)&valid
            angle=np.minimum((d-r+step*.25).clip(0),step)/6371.
            dest=origin[:,None]*np.cos(angle[:,:,None])+unit*np.sin(angle[:,:,None])
            dist=np.nan_to_num(6371*np.arccos(np.clip(dest@xyz.swapaxes(1,2),-1,1)),nan=1.e6)
            def change(r):return ((dist<=r)&valid[:,None]).sum(2)-((d<=r)&valid).sum(1,keepdims=True)
            def loss(r):return ((dist>r)&(d[:,None]<=r)&valid[:,None]).any(2)
            safe=~loss(750)&~loss(2500)&~loss(200)
            near=((d<=25)&valid).sum(1)
            overlap=((d<=200)&valid).sum(1)
            score=change(200)+change(750)+change(2500)
            for tag,ok in [('safe',safe&~loss(25))]:
                allowed=candidate&ok&(change(r)>=1)
                j=np.where(allowed,score-.01*angle,-1e9).argmax(1)
                chosen=dest[i,j]
                gates={'d':k<6,'weak':near<=1,'single':overlap<=1,'vague':~s.text[i,k],'unknown':(k<6)&(near<=1),'n':s.n,'G':k==6,'noV':~s.spec[:,7],'typed':(k<6)&(old<14),'lex':old>=20,'agree':(overlap>1)&(near<=1),'known':(k<6)&(old>=14),'raw':(near<=1)&(old<6),'numeric':(k<6)&(w[i,k]=='')}
                yield (r,step,tag),chosen,{key:m&allowed[i,j] for key,m in gates.items()}
def evalbroad():
    data=[]
    for b,s,k,w,inputs,g,old,h,info in cases38():
        row={}
        for tag,chosen,gates in trials41(b,s,k,w,inputs,g,old):
            y=(distance3(chosen,embed(b.gt))[:,None]<=RADII)-h[b.i,old]
            for key,gate in gates.items():row[tag,key]=y[gate].sum(0)
        data.append(row)
    return {key:np.stack([r[key] for r in data]) for key in data[0]}
if __name__=='__main__':
    from country41 import review41
    y=evalbroad();review41(y)
    for key,v in y.items():
        if key[0][1]==20:print(key[1],v[:2].sum(0),v[2],v[3:].sum(0))
