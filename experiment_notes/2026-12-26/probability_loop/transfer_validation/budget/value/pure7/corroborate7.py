from contrast7 import *

def correction(s,r=750,sl=True):
    # Beta posterior with global base rate, effective n in images rather than draws.
    D=s.D;c=s.cc;valid=s.ok[:,:6]&(c[:,:6]>0)
    eq=(c[:,:,None]==c[:,None,:6])&valid[:,None]
    mask=(D[:,:6,:6]<=r).sum(2)>=4
    def count(f):
        h=np.bincount(c[:,:6].ravel(),weights=(valid*f).ravel(),minlength=int(c.max())+1)
        return h[c]-(eq*f[:,None]).sum(2)
    total=count(valid)
    return (count(mask)-total*mask[valid].mean())/(total+(30 if sl else 1.e-6))
def test(s):
    finish,m,f,mat,z=stats(s)
    out={}
    D=s.D
    a=s.a;i=s.i
    old=finish(f)
    for r in [200,750,2500]:
        g=correction(s,r)
        for t in [.5,1.]:
            score=f+(mat*(np.exp(t*g)-1)[:,None]).sum(2)
            k=finish(score)
            protect=(D[i,old,:6]<=200).sum(1)>=2
            guard=s.spec[i,old] & ((D[i,old,:7]<=200).sum(1)>=2)
            veto=(D[i,old,7]<=200)&s.spec[:,7]&(D[i,old,6]<=200)
            for tag,w in [('all',i<0),('guard',guard|veto),('prot',protect|guard|veto),('text',s.text[i,old]&s.spec[i,old])]:
                out[str((r,t))+tag]=np.where(w,old,k)
    return out
if __name__=='__main__':screen(test)
