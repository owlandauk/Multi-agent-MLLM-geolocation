from trials38 import *
from nations41 import *
def distribution41(b,s,metadata):
    bank=nationbank('lookup')
    xyz=embed(np.where(s.ok[:,:,None],b.P,np.nan))
    def mass(key,r):
        ids=metadata.offers[:,key]
        center=bank.centers[ids]
        w=bank.weights[ids]*metadata.confidence[:,key,:,None,None]
        d=xyz@center.reshape(len(s.i),-1,3).transpose(0,2,1)
        return (d>=np.cos(r/6371))@w.reshape(len(s.i),-1,3)
    for key in [0,1]:
        regional=mass(key,2500)
        local=mass(key,750)
        for tag,col in [('flat',0),('balanced',1),('size',2)]:
            yield (key,tag),regional[:,:,col],local[:,:,col]
def rules(b,s,k,w,inputs,g,old,metadata):
    i,D,a=s.i,s.D,s.a
    finish,m,f,mat,z,oldx=terms(s)
    present=z[3]
    out={}
    for tag,wide,local in distribution41(b,s,metadata):
        for name,change in [('add',wide),('local',local),('replace',wide-present),('joint',wide+local-present)]:
            for power in [1.,2.,4.]:
                j=finish(f+power*change,m+.5*power*change)
                gap=D[i,j,k]
                ok=s.v&(gap>200)&(D[i,j,oldx]>200)
                for label,gate in [('far',gap>2500),('near',gap<=2500),('coarse',~s.spec[:,7]),
                                   ('distant',~s.spec[:,7]&(gap>2500)),('direct',k<6)]:
                    out[tag,name,power,label]=np.where(ok&gate,j,old)
    return out
def eval41(fn):
    rows=[]
    for j,(b,s,k,w,inputs,g,old,h,info) in enumerate(cases38()):
        metadata=nations(DEV[min(j,2)],b,s)
        choices=fn(b,s,k,w,inputs,g,old,metadata)
        base=h[s.i,old]
        rows.append({key:(h[s.i,v]-base).sum(0) for key,v in choices.items()})
    return {key:np.stack([r[key] for r in rows]) for key in rows[0]}
def review41(y):
    rank37(y)
    for k,v in sorted(y.items(),key=lambda z:-min(z[1][2,4],z[1][3:,4].sum()))[:5]:
        print(k,v[:2].sum(1),v[2],v[3:].sum(0))
if __name__=='__main__':review41(eval41(rules))
