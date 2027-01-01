from bench import *
from stopping import *
def build(b,mode='value',kind='support',u=.75):
    i,D,a=b.i,b.D,b.a
    d=D[i,a][:,C]
    ag=D[i,a,1]
    out=b.idx.copy()
    scores=[]
    for j in range(4):
        k=out[:,j]
        paid=bool(j%2)
        out[:,j]=terminal(k,a,ag,b.city,d,D[i,a,3],D[:,3,C],D[i,k,3],paid,kind)
        if j>=2 and kind not in ("old","unprotected"):out[:,j]=protect(out[:,j],ag,b.city,D[:,2,C],D[i,a,2])
        if not paid:scores.append(priority(d,ag,b.city,b.x0 if not j else b.x1,mode,u))
    return np.stack(scores,axis=1),out
def run(b,mode,kind,p,u=.75):
    s,idx=build(b,mode,kind,u)
    x=select(b,np.where(b.v,s[:,1],s[:,0]),p)
    return b.labels[b.i,idx[b.i,b.v*2+x]]
if __name__=='__main__':
    data=[read(ds) for ds in DS]
    for mode in ('old','rule','value'):
        for p in [.5,.6,.7,.8]:
            print(mode,p,*[summary(b,run(b,mode,'support',p))[0].tolist() for b in data])
    for kind in ['old','no_medoid','safe','regional','local','strict']:
        print(kind,*[summary(b,run(b,'value',kind,.6))[0].tolist() for b in data])
