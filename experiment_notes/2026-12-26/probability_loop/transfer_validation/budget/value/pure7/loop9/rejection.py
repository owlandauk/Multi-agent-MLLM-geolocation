from locked9 import *
def rules(b,s,k,skip,j):
    i,D,a=s.i,s.D,s.a
    far=D[i,k,skip]>2500
    close=D[i,k,skip]<=200
    if j=='v':
        rel=s.text[:,7]
        ind=D[:,:7,7].min(1)<=750
        support=(D[:,:7,7]<=750).sum(1)>=2
        vague=s.conf[:,0]<=.6
        alt=~s.spec[:,7]
    else:
        rel=s.text[:,9:].sum(1)>=3
        ind=(D[:,:7,9:].min(1)<=750).sum(1)>=2
        support=(D[:,9:,9:]<=750).sum(1).max(1)>=3
        vague=(D[:,6,9:]<=750).sum(1)<2
        alt=s.spec[:,9:].sum(1)<3
    diff=(D[i,skip,:6]<=750).sum(1)-(D[i,k,:6]<=750).sum(1)
    diff2=(D[i,skip,:6]<=2500).sum(1)-(D[i,k,:6]<=2500).sum(1)
    freq=popularity(s.cc)
    bias=freq[i,k]>freq[i,skip]
    out={}
    for tag,mask in [('miss',~rel),('rare',~ind),('weak',~support),('unc',vague),('coarse',alt),('freq',bias),('generic',~s.text[i,k]),('other',s.spec[i,skip]),('vague',~rel&vague),('small',diff>0),('big',diff2>0),('opp',~rel&bias),('often',freq[i,k]>.15),('home',~bias&rel),('both',~rel|~ind)]:
        for label,gate in [('far',far),('move',~close),('mid',~close&~far),('change',~close&(diff>0)),('bias',far&bias)]:
            out[j+tag+label]=np.where(mask&gate,skip,k)
    return out
def study(name):
    b=cohort7(name);t=table(name);i=b.i
    c=t[2*b.v+b.paid,i];s=visible(b)
    r=rules(b,s,c,t[b.paid.astype(int),i],'v')
    r.update(rules(b,s,c,t[2*b.v,i],'n'))
    return {key:score(b,k,c) for key,k in r.items()}
if __name__=='__main__':
    data=[study(ds) for ds in DEV]
    y={k:np.stack([r[k] for r in data]) for k in data[0]}
    disp({k:v for k,v in y.items() if v.sum(1).min()>=-1 and v[2].sum()>=5 or v[:,4].min()>=-1 and v[2,4]>=12})
