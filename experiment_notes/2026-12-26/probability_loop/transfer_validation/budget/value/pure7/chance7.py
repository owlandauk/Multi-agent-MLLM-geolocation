from decision8 import *
def actions(b,sl=True,dst=True):
    return np.stack([decide(visible(b,np.full(len(b.i),v,bool),np.full(len(b.i),n,bool)),sl,dst)
                     for v,n in product([False,True],repeat=2)])

def plan_n(b,p,u,sl=True,dst=True,mode='settle'):
    i=b.i; a=b.a; d=b.D[i,a,6]; base=immediate(b,sl,dst)
    h=1/(1+(2000/np.maximum(d,1))**2)
    if mode=='settle':effect=np.array([0.,-1.,-1.,1.,.5,0.,0.,1.])
    elif mode=='diffuse':effect=np.array([1.,-1.,-1.,1.,.5,0.,.5,1.])
    elif mode=='boost':effect=np.array([0.,0.,0.,1.,.5,0.,0.,1.])
    elif mode=='only':effect=np.array([0.,0.,0.,1.,1.,0.,0.,0.])
    elif mode=='support':effect=np.array([-1.,0.,0.,1.,1.,0.,0.,0.])
    elif mode=='blank':effect=np.array([-1.,0.,0.,0.,0.,0.,0.,0.])
    elif mode=='info':effect=np.array([0.,-.5,-.5,1.,1.,0.,0.,.5])
    elif mode=='repeat':effect=np.array([-1.,-.5,-1.,1.,.5,0.,0.,1.])
    now=.12*h
    later=base[:,None]+.025*effect
    price=np.partition(base,len(i)-b.vlim)[len(i)-b.vlim]
    continuation=(p*np.maximum(later-price,0)).sum(1)-np.maximum(base-price,0)
    post=np.column_stack([base,later[i,event(b)]])
    return now+continuation,now,post
def assess(name):
    b=cohort7(name);p,u=prediction(name);i=b.i
    t=actions(b);ref=b.hit[i,t[2*b.v+b.paid,i]]
    out={}
    for mode in ['settle','diffuse','boost','only','support','blank','info','repeat']:
        q,now,n=plan_n(b,p,u,mode=mode)
        for tag,h in [('bell',q),('my',now)]:
            k=plan(b,t,h,n)
            out[mode+tag]=(b.hit[i,k]-ref).sum(0)
    return out
if __name__=='__main__':
    data=[assess(name) for name in DEV]
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})
