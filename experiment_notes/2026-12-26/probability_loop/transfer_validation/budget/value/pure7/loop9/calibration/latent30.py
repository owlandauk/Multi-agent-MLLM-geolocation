from option29 import *
def event30(b):
    # Evaluated only on the bought-V branch or on the pilot.
    i,a=b.i,b.a
    x=b.H[i,a];g=b.H[:,6]
    vote=b.H[:,:6].max(1)
    confidence=b.conf[:,0]
    distance=b.D[i,a,7]
    near=distance<=2500
    return {'unresolved':np.maximum(x,g)<.5,'noA':x==0,'noG':g==0,'out':vote==0,
            'G':g>x,'alternative':vote>np.maximum(x,g),'ambiguous':confidence<.7,
            'conflict':(x<.5)&~near,'straight':(x>=.5)&near,'unsupported':(vote<.5)&(g<.5),
            'weak':(x<.5)&(g<.5)&(confidence<.7)}
def expand30(b,p,y):
    # Conditional probability of y given V type and initial evidence from paid pilots.
    pilot=first_wave(b);z=obs(b)[pilot]
    cond=pre(b)
    mass=np.eye(8)[z]
    count=mass.sum(0)
    rate=((mass*y[pilot,None]).sum(0)+2)/(count+4)
    for col in [0,1]:
        table=np.zeros((cond[:,col].max()+1,8,2))
        np.add.at(table,(cond[pilot,col],z),np.column_stack([y[pilot],np.ones(len(z))]))
        r=table[cond[:,col]]
        rate=(r[:,:,0]+16*rate)/(r[:,:,1]+16)
    return np.column_stack([p*(1-rate),p*rate])
def route30(b,p,skip,now,n,flag,prob,price,width,weight):
    def option(x):
        return (np.maximum(x+width,0)**2-np.maximum(x-width,0)**2)/(4*width)
    nominal=skip[:,None]*np.array([1.,1.,.25,.5,.5,1.,1.,1.])
    later=np.column_stack([nominal,nominal*(1+weight)])
    continuation=(prob*option(later-price[:,None])).sum(1)-option(skip-price)
    rank=np.column_stack([skip,n[:,1]*(1+weight*flag)])
    return now+.2*continuation,now,rank
def control30(b,words,p,q,now,n):
    price,width=price29(b,p)
    for name,y in event30(b).items():
        prob=expand30(b,p,y)
        for gain in [.25,-.25]:
            yield (name,gain),*route30(b,p,n[:,0],now,n,y,prob,price,width,gain)
if __name__=='__main__':assess29(control30)
