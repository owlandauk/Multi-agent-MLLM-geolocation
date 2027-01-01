from rings25 import *
from duplicate17 import bygroup
def signals(b,s,k,inputs):
    i,D,a=s.i,s.D,s.a
    x=np.where(k>=14,k-14,k)
    point=inputs[1][i,x]
    gap=geo(point,b.P[i,x])
    old=D[i,x]
    new=geo(point[:,None],np.where(s.ok[:,:,None],b.P,np.nan))
    valid=layers(s)[4]
    def change(r):
        return ((new<=r)&valid).sum(1)-((old<=r)&valid).sum(1)
    def soft(r):
        return np.nansum(valid*(1/(1+(new/r)**2)-1/(1+(old/r)**2)),1)
    fresh=(new[:,:6]<25).sum(1)
    near=gap>25
    out={}
    for tag,use in [('lose',change(200)<0),('wide',change(750)<0),('soft',soft(200)<0),('early',old[:,6]<200),('weak',fresh==0),('orig',x==a),('v',~s.spec[:,7]),('any',i>=0)]:
        for label,rule in [('far',near),('all',i>=0),('strict',near&(change(200)<0)),('local',near&(change(25)<0))]:
            out[tag,label]=use&rule&(k>=14)
    return out
def case(ds):
    b,s,k,_,_=current24(ds);i=s.i
    old=b.hit[i,k]
    delta=b.hit[i,np.where(k>=14,k-14,k)]-old
    return {key:bygroup(ds,delta*mask[:,None]) for key,mask in signals(b,s,k,lookup15(ds,b)).items()}
if __name__=='__main__':
    y=[case(ds) for ds in DEV]
    for key in y[0]:
        a=np.vstack([d[key].sum(0) for d in y])
        if key[0]=='any' or a[-1,2]>3:print(key,a[:2].sum(1),a[-1])
