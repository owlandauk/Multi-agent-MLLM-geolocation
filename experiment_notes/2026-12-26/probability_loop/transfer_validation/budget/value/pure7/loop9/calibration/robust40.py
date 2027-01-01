from uncertainty40 import *
def controls(b,p,q,now,n,simple,lex):
    pilot=first_wave(b)
    confident=(2*(obs(b)[pilot]>=2).sum()-pilot.sum())>1.96*np.sqrt(pilot.sum())
    yield 'current',q,now,n
    def center(v):return v-np.partition(v,len(b.i)-b.vlim)[len(b.i)-b.vlim]
    def rank(v):return np.argsort(np.argsort(v,kind='stable'),kind='stable')/len(v)
    def caution(base,value,amp):
        # pool centered priority margins across alternative immediate scores
        return center(base)*(1-amp)+center(value)*amp
    def band(x,y):
        return np.maximum(np.minimum(x,y),0)+np.minimum(np.maximum(x,y),0)
    future=q-now
    baseline=center(simple)
    val=center(now)
    for key,u in [('hard',band(baseline,val)),('low',np.minimum(baseline,val)),('high',np.maximum(baseline,val)),('average',.5*(baseline+val))]:
        for w in [0.,.5]:
            v=u+w*(val-u)
            if confident:v=val
            yield (key,w),v+future,v,n
    # Compare pre-N allocation with a rollout of the value of waiting.
    option=simple+future
    for name,w in [('half',.5),('valid',p[:,2:].sum(1)),('weak',p[:,:2].sum(1)),('strong',p[:,2]),('low',.25),('high',.75)]:
        def score(key,alt,ranked=False):
            if confident:return key
            if ranked:return caution(rank(alt),rank(key),w)
            return caution(alt,key,w)
        yield ('mix',name),score(q,option),score(now,simple),n
        yield ('rank',name),score(q,option,True),score(now,simple,True),n
    for w in [0.,.25,.5,.75,1.]:
        scale=np.std((now-simple)[~pilot])
        mid=val-baseline
        for tag,offset in [('bounded',mid.clip(-w*scale,w*scale)),('threshold',np.sign(mid)*np.maximum(0,np.abs(mid)-w*scale)),('penalty',np.minimum(w*scale,mid)),('credit',np.maximum(-w*scale,mid))]:
            v=val if confident else baseline+offset
            yield (tag,w),v+future,v,n
if __name__=='__main__':
    y=screen40(controls)
    for k,v in sorted(y.items(),key=lambda z:-min(z[1][2,5],z[1][3:,5].sum()))[:4]:
        print(k,v[2,:],v[3:,:].sum(0))
