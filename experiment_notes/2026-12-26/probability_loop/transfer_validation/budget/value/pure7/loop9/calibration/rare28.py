from rings25 import *
def screen28(fn):
    def call(b,s,k):
        ds=next(ds for ds in DEV if cohort7(ds) is b)
        inputs=lookup15(ds,b)
        return fn(b,s,k,inputs,geoinfo(ds))
    return screen25(call)
def votes28(s,names):
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    w=np.where(valid,names,'')
    word=w!=''
    eq=(w[:,:,None]==w[:,None])&word[:,None]
    same=eq&(s.cc[:,:,None]==s.cc[:,None])
    rep=same.sum(2)
    _,code=np.unique(w,return_inverse=True)
    code=code.reshape(w.shape)
    hist=np.bincount(code[:,:7].ravel(),minlength=int(code.max())+1)
    freq=hist[code]-eq[:,:,:7].sum(2)
    rarity=np.log1p(len(i)/(10+freq))*word
    near=(D<=200)&word[:,None]
    diff=near&~same
    unique=((near.astype(float)@np.divide(1.,rep.clip(1))[:,:,None])[:,:,0])
    return valid,w,freq,rep,rarity,diff,unique
def alternatives(b,s,k,inputs,info):
    i,D,a=s.i,s.D,s.a
    valid,w,freq,rep,rarity,diff,unique=votes28(s,info.named)
    g=inputs[1]
    numeric=geo(b.P[:,:6],g[:,:6])
    diag=D[i,k,:6]
    scope=(diag>200)&(diag<=750)&valid[:,:6]&(w[:,:6]!='')
    overlap=(w[:,:6]==w[i,k,None])
    old=rep[i,k]
    alt=scope&~overlap
    out={}
    for key,filter in [('samecountry',s.cc[:,:6]==s.cc[i,k,None]),('agrees',numeric<25),('coherent',numeric<200),('specific',numeric<1),('unnamed',np.isnan(numeric)),('fresh',diff[:,:6].any(2)),('repeat',rep[:,:6]>1),('rare',freq[:,:6]<=5)]:
        for mode,score in [('rarity',rarity),('new',unique),('mixed',rarity+unique)]:
            ok=alt&filter
            j=np.where(ok,score[:,:6],-1e8).argmax(1)
            use=ok[i,j]&(rarity[i,j]>rarity[i,k])
            for name,m in [('direct',k<6),('g',k==6),('repeat',old>1),('local',unique[i,j]>unique[i,k]),('weak',~s.spec[:,7])]:
                out[key,mode,name]=np.where(use&m,j,k)
    return out
if __name__=='__main__':
    y=screen28(alternatives)
    for k,v in sorted(y.items(),key=lambda z:-z[1][:,2].sum())[:6]:print(k,v[:2].sum(0),v[2:].sum(0))
