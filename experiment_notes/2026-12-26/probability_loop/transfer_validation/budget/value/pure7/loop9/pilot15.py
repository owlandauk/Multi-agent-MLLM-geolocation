"""Estimate branch changes with actual first-wave responses only."""
from scenarios14 import *
def initial_tables(b):
    # Mask all unpaid V and all names before simulating the two actions.
    v=first_wave(b)
    off=np.zeros_like(v)
    pts=[]
    for mask in (off,v):
        s=visible(b,mask,off)
        k=final(b,s,False,False)
        if mask.any():
            r=trust(s,False,False,'weighted')
            back=pts[0]
            use=(s.D[b.i,k,back]>2500)&(r[b.i,back]>r[b.i,k])
            k=np.where(use,back,k)
        pts.append(revise13(s,k,False,False))
    return v,pts[0],pts[1]
def event_values(b):
    v,x,y=initial_tables(b)
    j=b.i[v]
    gap=b.D[j,x[v],y[v]]
    t=np.column_stack([gap>1,gap>25,gap>200,gap>750,gap>2500])
    # Positive disagreements in the unpaid half have to be forecast.
    evidence=b.D[j,:8,:7]
    dy=evidence[np.arange(len(j)),y[j]]
    dx=evidence[np.arange(len(j)),x[j]]
    def witness(d):
        return sum(1/(1+(d/r)**2) for r in [200,750,2500]).mean(1)
    jump=witness(dy)-witness(dx)
    flips=(b.spec[j,y[j]].astype(float)-b.spec[j,x[j]])
    return v,np.column_stack([t,jump,flips])
def posterior_gain(b,p):
    v,gain=event_values(b)
    z=obs(b)[v]
    h=pre(b)
    n=len(z)
    hist=np.zeros((n,8,1+gain.shape[1]))
    hist[np.arange(n),z,0]=1
    hist[np.arange(n),z,1:]=gain
    pop=hist.sum(0)
    rho=pop[:,1:]/pop[:,0,None].clip(1)
    for level in range(2):
        mem=np.zeros((h[:,level].max()+1,8,hist.shape[2]))
        np.add.at(mem,h[v,level],hist)
        count=mem[h[:,level]]
        rho=(count[:,:,1:]+10*rho)/(count[:,:,0,None]+10)
    return rho
def gen(b,p,u,q,now,n):
    actual=posterior_gain(b,p)
    counter=u[:,:,0]+.25*u[:,:,3]+.5*u[:,:,6]
    result={'r13':(q,now,n)}
    for label,a in [('fine',actual[:,:,0]),('mid',actual[:,:,2]),('far',actual[:,:,4]),('multi',actual[:,:,:5].mean(2)),('signed',actual[:,:,5]),('specific',actual[:,:,6]),('covered',.25*actual[:,:,2]+.5*actual[:,:,4])]:
        for tag,w in [('add',a),('replace',a-counter)]:
            for scale in [.05,.1,.2]:
                d=scale*(p*w).sum(1)
                result[label,tag,scale]=q+d,now+d,n
    return result
if __name__=='__main__':show(scenario_score(gen))
