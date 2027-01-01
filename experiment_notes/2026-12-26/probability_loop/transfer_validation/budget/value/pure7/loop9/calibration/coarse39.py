from trials38 import *
def candidates(b,s,k,w,inputs,g,old,lookup):
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    finish,m,f,mat,z,oldx=terms(s)
    alt=lookup.places[:,7]
    dp=geo(np.where(valid[:,:,None],b.P,np.nan),alt[:,None])
    gap=geo(points37(b,inputs,g)[i,old],alt)
    near=(dp[:,:6]<200).sum(1)
    active=s.v&~s.spec[:,7]&np.isfinite(gap)
    out={}
    for name,l in [('neighbor',dp<=200),('metro',dp<=25),('kernel',sum(1/(1+(np.nan_to_num(dp,nan=1e6)/r)**2) for r in [200,750,2500]))]:
        for power in [.5,1.,2.,4.]:
            delta=l*power
            j=finish(f+delta,m+.5*delta)
            dist=D[i,j,k]
            scope=(dist>200)&(D[i,j,oldx]>200)&active
            for key,gate in [('all',i>=0),('near',dist<=2500),('far',dist>2500),
                             ('anchor',k==6),('direct',k<6),('local',near>0),('fresh',dp[i,j]<200),
                             ('confirm',dp[i,j]<25),('n',s.n),('new',~s.n)]:
                out[name,power,key]=np.where(scope&gate,j,old)
    return out
def eval39(fn):
    data=[]
    for j,(b,s,k,w,inputs,g,old,h,info) in enumerate(cases38()):
        lex=access37(DEV[min(j,2)],b,s)
        alt=lex.places[:,7]
        extended=np.concatenate([h,(geo(alt,b.gt)[:,None,None]<=RADII)],1)
        choices=fn(b,s,k,w,inputs,g,old,lex)
        base=h[s.i,old]
        data.append({key:(extended[s.i,v]-base).sum(0) for key,v in choices.items()})
    return {key:np.stack([r[key] for r in data]) for key in data[0]}
def review39(y):
    rank37(y)
    for k,v in sorted(y.items(),key=lambda z:-min(z[1][2,4],z[1][3:,4].sum()))[:4]:
        print(k,v[:2].sum(1),v[2],v[3:].sum(0))
if __name__=='__main__':review39(eval39(candidates))
