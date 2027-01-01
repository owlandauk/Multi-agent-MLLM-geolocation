from experiment import *
from dataclasses import replace

def immediate(b,sl,dst):
    D,i,a=b.D[:,:7,:7],b.i,b.a
    e=First(D[i,a,:6],D[i,a,6],b.spec[:,6],a,b.tie)
    # No N has been seen at this point, and X is not an available action.
    nm={'paid':np.zeros(len(i),bool),'nn':np.zeros(len(i),int),
        'near':np.zeros(len(i),bool),'consensus':np.zeros(len(i),bool)}
    opt=replace(REGIONAL,lookahead=False,sl=sl,dst=dst)
    q,_=SequentialPlanner(opt).initial(e,nm)
    return first_stage(D,a,q)

def policy(b,p,u,sl=True,dst=True,scale=.2,utility='regional'):
    i=b.i
    base=immediate(b,sl,dst)
    r=u[:,:,:3].copy()
    if utility=='move':r=u[:,:,3:6]
    if utility=='far':r=u[:,:,6:9]
    if utility=='regional':
        # Value a possible regional revision above an unsupported one.
        r+=u[:,:,3:6]*.25+u[:,:,6:9]*.5
    q,now,skip,later=bellman(p,r)
    key=np.column_stack([skip,later[i,b.z]])
    return base+scale*q,base+scale*now,base,key

def main(name,mode='oploc'):
    b=load7(name)
    t=bank(b,mode)
    p,u=cross(name,b,mode)
    out={}
    D,i,a=b.D,b.i,b.a
    g=D[i,a,6]
    for util in ['signed','move','far','regional']:
        q,now,base,n=policy(b,p,u,utility=util)
        for tag,k in [('q',q),('my',now),('react',base)]:
            out[util+tag]=delta(b,simulate(b,t,k,n))
    n=np.repeat(g[:,None],2,axis=1)
    out['fixed']=delta(b,simulate(b,t,base,n))
    out['gate']=delta(b,simulate(b,t,base,np.repeat(b.paid[:,None]*1.,2,axis=1)))
    out['old']=delta(b,t[2*b.v+b.paid,b.i])
    return out
if __name__=='__main__':
    data=[main(name) for name in DEV]
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})
