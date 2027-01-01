from retrieve31 import *
def update31(b,s,k,names):
    i,D,a=s.i,s.D,s.a
    finish,m,f,mat,z,old=terms(s)
    protect=s.spec[:,7]&(D[i,k,7]<200)
    sup=support31(b,s,names)
    out={}
    for tag,score in [('wide',sup[:,:,2]),('zone',sup[:,:,1]),('fine',sup[:,:,0]),('joint',sup.mean(2))]:
        for gain in [1,2,4]:
            j=finish(f+gain*score,m+.5*gain*score)
            gap=D[i,j,k];use=(gap>200)&(D[i,j,old]>200)
            for label,valid in [('raw',k<6),('weak',~protect),('g',k==6),('low',~s.spec[:,7])]:
                for tier,scope in [('far',gap>2500),('near',gap<=2500)]:
                    out[tag,gain,label,tier]=np.where(use&valid&scope,j,k)
    return out
if __name__=='__main__':show29(run29(update31))
