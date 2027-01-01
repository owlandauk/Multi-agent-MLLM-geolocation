from transfer7 import *
def test(s):
    finish,m,f,mat,z=stats(s)
    k=finish(f);i=s.i;D=s.D
    g=correction(s)
    n=finish(f+(mat*(np.exp(g)-1)[:,None]).sum(2))
    out={}
    for tag,w in [('coarse',~s.spec[:,7]),('noV',~s.v),('name',s.n),('blank',~s.text[i,k]),('greedy',~s.text[:,0]),('standalone',D[i,k,6]>750),('miss',~s.text[:,7]),('high',s.conf[:,0]>.7),('blankG',~s.text[:,6]),('vague',s.text[:,:6].sum(1)<=3),('specific',s.spec[i,k]),('split',(D[i,k,:6]<=750).sum(1)<3),('rare',popularity(s.cc)[i,k]>.15),('far',(D[i,k,n]>2500)),('weak',~s.text[:,7]|~s.text[:,6]),('mixed',~s.spec[:,7]|~s.text[i,k]),('cluster',(D[i,k,:6]<=2500).sum(1)>=4)]:
        out[tag]=np.where(w,n,k)
    return out
if __name__=='__main__':screen(test)
