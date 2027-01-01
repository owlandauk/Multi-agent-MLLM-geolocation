from national41 import *
def guard41(b,s,k,w,inputs,g,old,metadata):
    i,D,a=s.i,s.D,s.a
    finish,m,f,mat,z,oldx=terms(s)
    out={}
    meta=characteristic(b,s,metadata)
    for tag in ('regional','flat'):
        v=meta[tag]*(metadata.claims!=0)*z[4]
        delta=(mat*np.expm1(.5*v[:,None])).sum(2)
        j=finish(f+delta,m+.5*delta)
        gap=D[i,j,k]
        ok=(gap>2500)&(D[i,j,oldx]>200)
        prior=D[i,k];post=D[i,j]
        def gain(r):return ((post<=r)&z[4]).sum(1)-((prior<=r)&z[4]).sum(1)
        for label,gate in [('all',i>=0),('noV',~s.spec[:,7]),('N',s.n),('direct',k<6),('g',k==6),('skip',~s.n)]:
            for name,signal in [('loose',gain(200)>=0),('strict',gain(200)>0),('fine',gain(25)>=0),('gain',gain(750)>0),('pair',gain(200)+gain(750)>=0),('wide',gain(2500)>0),
                                ('anchor',post[:,6]<=200),('small',(post[:,:6]<200).sum(1)>=2),('weak',(prior<200).sum(1)<=1),('country',s.H[i,j]>s.H[i,k]),('smallmove',v[i,j]>v[i,k])]:
                out[tag,label,name]=np.where(ok&gate&signal,j,old)
    return out
if __name__=='__main__':
    y=eval41(guard41);review41(y)
    for k,v in sorted(y.items(),key=lambda z:-min(z[1][2,4],z[1][3:,4].sum())):
        if v[2,4]>=3 and v[:3].sum(1).min()>=0 and v[:3,2].min()>=-1:print(k,v[:2].sum(1),v[2],v[3:].sum(0))
