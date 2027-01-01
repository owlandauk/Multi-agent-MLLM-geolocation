"""Directed co-occurrence of anchors and samples, excluding the current image."""
from trials37 import *
def direction37(b,s,w,code='text'):
    i=s.i
    valid=layers(s)[4]
    if code=='text':
        valid=valid&(w!='')
        _,keys=np.unique(np.where(valid,w,''),return_inverse=True)
        keys=keys.reshape(valid.shape)
    else:keys=prior9(b,s,int(code))
    width=int(keys.max()+1)
    pair=keys[:,:,None].astype(np.int64)*width+keys[:,None,:]
    equal=(keys[:,:,None]==keys[:,None,:])&valid[:,None]
    right=equal[:,:,1:6].sum(2)
    same=equal.astype(float)
    good=(valid[:,:,None]&valid[:,None]&~equal)
    close=(s.D<=2500)&good
    result={}
    for tag,a in [('G',6),('B',0)]:
        base=pair[:,a,1:6][good[:,a,1:6]]
        ids,n=np.unique(base,return_counts=True)
        pos=np.searchsorted(ids,pair)
        ids=np.r_[ids,-1]; n=np.r_[n,0]
        allcount=n[pos]*(ids[pos]==pair)
        own=same[:,:,a,None]*right[:,None,:]*good
        forward=allcount-own
        reverse=forward.swapaxes(1,2)
        assert np.all(forward>=0)
        stat=(forward-reverse)/(forward+reverse+4)
        counts=equal[:,:,:7].sum(2)
        weights=valid[:,:7]/counts[:,:7].clip(1)
        for label,mask in [('near',close),('all',good)]:
            data=(stat[:,:,:7]*mask[:,:,:7])@weights[:,:,None]
            result[tag,label]=data[:,:,0]
    return result
def alternatives(b,s,k,w):
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    gap=D[i,k]
    direct=(D[:,:,:6]<=200).sum(2)
    fine=(D[:,:,:6]<=25).sum(2)
    safe=~((D[i,k,None]<=2500)&(D>2500)&valid[:,None]).any(2)
    protect=s.spec[:,7]&(D[i,k,7]<200)
    out={}
    for form in ('text',100,500):
        r=direction37(b,s,w,form)
        for label in ('near','all'):
            for tag,z in [('B',r['B',label]),('G',r['G',label]),('both',r['B',label]+r['G',label])]:
                z=-z;gain=z-z[i,k,None]
                for kind,rule in [('veto',~protect[:,None]),('vote',direct>direct[i,k,None]),('anchor',D[:,:,0]<=25),('any',valid),('twice',direct>=2)]:
                    ok=valid&(gap>200)&(gap<=2500)&safe&((D<=750).sum(2)>=(D[i,k]<=750).sum(1,keepdims=True))&rule&(gain>.25)
                    j=np.where(ok,z+.1*fine,-1.e8).argmax(1)
                    out[form,tag,label,kind]=np.where(ok[i,j],j,k)
    return out
if __name__=='__main__':rank37(assess37(alternatives))
