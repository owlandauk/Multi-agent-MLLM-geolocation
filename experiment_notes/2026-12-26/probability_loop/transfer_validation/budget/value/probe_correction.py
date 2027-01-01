from screen import *
from correction import prepare,payoff,forecast

def models(f):
    D,a,city,specific,street,_=f
    z=prepare(D,a,city,specific,street)
    out={}
    for wid in [25,200]:
        rew=payoff(D,z['s'],z['w'],wid)
        const=np.ones_like(z['alpha'])
        for name,alpha in [('prior',z['alpha']),('flat',const*.5),('shrink',z['alpha']*.5),('echo',const*0),('clean',const)]:
            out[name+str(wid)]=forecast(z,rew,alpha)
        out['supported'+str(wid)]=forecast(z,rew,coverage=z['confidence'])
        out['nofeedback'+str(wid)]=forecast(z,rew,belief=z['pre'])
        out['all'+str(wid)]=forecast(z,rew,coverage=np.ones(len(a)))
    return out

def assess(b):
    frozen(b)
    r=models(b.f)
    called=select(b,b.orders['plan'])
    data={}
    for tag,values in r.items():
        net=values[:,0]-values[:,1]
        ids=np.flatnonzero(b.pool)
        order=ids[np.lexsort((b.tie[ids],-net[ids]))]
        x=select(b,b.orders['plan']+net/5)
        for k,m in [('X',called),('high',order[:b.limit]),('top',order[:len(ids)//10]),('low',order[-len(ids)//10:]),('hybrid',x)]:
            h=b.delta[m]
            data[tag+k]=np.r_[len(h),values[m].sum(0),(h>0).sum(),(h<0).sum(),h.sum(),h.sum(0)]
    return data
if __name__=='__main__':
    s=compare(assess,('123','145','245','345'))
    for tag in [k[:-1] for k in s if k.endswith('X')]:
        u=s[tag+'X'].mean(1)
        delta=s[tag+'hybrid'].mean(1)-u
        print(tag, (u[:,1]-u[:,2]).round().astype(int),u[:,5].round().astype(int), 'gross',u[:,1:3].round().astype(int).tolist(),'add',delta[:,5].round(1),'broad',delta[:,-1].round(1))
