from chance7 import *

def first_wave(b):
    # Buy the high-value half of the batch before recalibrating P(V|context).
    return take(immediate(b,False,False),b.i>=0,b.tie,len(b.i)//2)

def updated(b,p):
    return posterior(b,p,first_wave(b))

def route7(b,p,u,sl=True,dst=True,mode='ratio',scale=.2):
    q,now,n=policy7(b,p,u,sl,dst,mode,scale)
    return q+first_wave(b)*5,now+first_wave(b)*5,n

def assess2(name):
    b=cohort7(name);p,u,old=forecast(name);i=b.i
    t=actions(b);ref=b.hit[i,t[2*b.v+b.paid,i]]
    post=updated(b,p)
    z=obs(b)
    def cal(prob):
        m=~first_wave(b)
        return [((prob-np.eye(8)[z])**2).sum(1)[m].mean(),-np.log(prob[i,z].clip(1.e-10))[m].mean()]
    print(name,np.round([cal(v) for v in (p,post)],3))
    out={}
    for mode in ['ratio','echo','blend','mix','sharp']:
        for scale in [.05,.2]:
            q,now,n=route7(b,post,u,mode=mode,scale=scale)
            for tag,h in [('bell',q),('my',now)]:
                k=simulate(b,t,h,n)
                out[mode+str(scale)+tag]=(b.hit[i,k]-ref).sum(0)
    return out
if __name__=='__main__':
    data=[assess2(name) for name in DEV]
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})
