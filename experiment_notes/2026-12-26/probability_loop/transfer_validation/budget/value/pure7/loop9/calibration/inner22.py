from neighborhood import *
def changes(b,s,k):
    i,D,a=s.i,s.D,s.a
    ok=layers(s)[4]
    x=D[i,k];y=D[i,a]
    names=s.text
    def support(g,r):return ((g<=r)&ok).sum(1)
    gap=x[i,a]
    scoped=(gap>25)&(gap<=200)&ok[i,a]
    out={}
    for tag,use in [('singleton',support(x,25)==1),('weak',~s.text[i,k]),('direct',k<6),('V',k==7),('G',k==6),('vague',~s.text[:,7]),('nocity',~s.spec[:,7]),('isolated',x[:,:6].min(1)>25),('any',i>=0)]:
        for ch,rule in [('200',support(y,200)>support(x,200)),('750',support(y,750)>support(x,750)),('25',support(y,25)>support(x,25)),('all',i>=0),('preserve',support(y,25)>=support(x,25)),('conf',s.conf[:,0]<.7)]:
            out[tag,ch]=np.where(scoped&use&rule,a,k)
    return out
if __name__=='__main__':
    y=assay21(changes)
    for k,v in y.items():
        a=np.vstack([v[:2],v[2:].sum(0)])
        if a[2,2]>=8 and a[:,2].min()>=0 and a[2,:2].sum()>-25:print(k,a.ravel())
