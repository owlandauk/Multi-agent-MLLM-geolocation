from distant29 import *
def mass29(s,names):
    valid,w,freq,rep,rarity,diff,unique=votes28(s,names)
    D=s.D
    weight=(w!='')/rep.clip(1)
    def mass(r):return ((D<=r)@weight[:,:,None])[:,:,0]
    def duplicate(r):return (((D<=r)&(w[:,None]!='')).sum(2)-mass(r))
    def soft(r):return ((1/(1+(D/r)**2))@weight[:,:,None])[:,:,0]
    return dict(near=mass(200),mid=mass(750),broad=mass(2500),net=mass(200)+mass(750)+mass(2500),
                both=mass(200)+mass(750),soft=soft(200)+soft(750)+soft(2500),
                repeat=-duplicate(2500),local=-duplicate(200),again=-duplicate(200)-duplicate(750)-duplicate(2500))
def adjust(b,s,k,names):
    finish,m,f,mat,z,old=terms(s)
    i,D,a=s.i,s.D,s.a
    out={}
    for tag,w in mass29(s,names).items():
        for gain in [.5,1.]:
            j=finish(f+gain*w,m+gain*w*.5)
            gap=D[i,k,j]
            ok=(gap>200)&(D[i,j,old]>200)
            for label,valid in [('far',gap>2500),('near',(gap<=2500)&~s.spec[:,7]),('geocode',k==6),('direct',k<6)]:
                out[tag,gain,label]=np.where(ok&valid,j,k)
    return out
if __name__=='__main__':show29(run29(adjust))
