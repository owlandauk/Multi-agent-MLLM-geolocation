from rejection import *
from evidence7 import opinion,combine

def trust(s,dst,sl,variant):
    i,D,a=s.i,s.D,s.a
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    freq=popularity(s.cc)
    support=(1-freq)*ok*(.5+.5*s.text)
    def mass(w,e):
        return opinion((w[:,None]*e).sum(2),w.sum(1,keepdims=True),sl)
    def blend(x,y):
        if not dst:
            return tuple(.5*(p+q) for p,q in zip(x,y))
        b,d,u=x;c,e,v=y
        return b*c+b*v+u*c,d*e+d*v+u*e,u*v+b*e+d*c
    def val(r):
        direct=support.copy();direct[:,6:]=0
        prompts=support-direct
        geo=prompts.copy();geo[:,9:]=0
        names=prompts-geo
        e=1./(1.+(D/r)**2)
        x=mass(direct,e);y=mass(prompts,e)
        if variant=='family':y=blend(mass(geo,e),mass(names,e))
        b,d,u=blend(x,y)
        if variant=='base':return b+.5*u
        if variant=='low':return b
        if variant=='upper':return b+u
        if variant=='prior':return b+u*(1-freq)
        if variant=='weighted':return (b+.5*u)*(1-freq)
        if variant=='anti':return b+u*(.5-.5*freq)
        if variant=='likelihood':return (b+.5*u)/(.5+freq)
        if variant=='specific':return b+u*.5*s.text
        return b+.5*u
    return val(200)+val(750)+2*val(2500)

def trial(b,t,v,n):
    s=visible(b,v,n);i=b.i
    c=t[2*v+n,i]
    out={}
    for variant in ['base','family','low','upper','prior','anti','weighted','likelihood','specific']:
        r=trust(s,True,True,variant)
        for tag,k in [('v',t[n.astype(int),i]),('n',t[2*v,i])]:
            delta=r[i,k]-r[i,c]
            for label,gate in [('far',s.D[i,c,k]>2500),('mid',(s.D[i,c,k]>200)&(s.D[i,c,k]<=2500))]:
                for cutoff in [0,.25,.5]:
                    use=gate&(delta>cutoff)
                    out[variant+tag+label+str(cutoff)]=score(b,np.where(use,k,c),c)
    return out
if __name__=='__main__':
    data=[trial(b:=cohort7(ds),table(ds),b.v,b.paid) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    disp({k:v for k,v in y.items() if v.sum(1).min()>=-1 and v[2].sum()>=5 or v[:,4].min()>=-1 and v[2,4]>=10})
