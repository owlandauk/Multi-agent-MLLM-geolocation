from names33 import *
def co33(b,s,k,names):
    i,D,a=s.i,s.D,s.a
    valid,w,freq,rep,rarity,diff,unique,stats=info33(s,names)
    out={}
    finish,m,f,mat,z,old=terms(s)
    for r in [200,750,2500]:
        direct,hier,new=stats(r)
        for tag,w in [('cross',np.sqrt(direct*new)),('aux',np.sqrt(hier*new)),('joint',np.sqrt((direct+hier)*new)),('count',new),('fresh',np.minimum(direct+hier,new)),('independent',np.sqrt(new)*(direct+hier>0))]:
            for power in [1.,2.]:
                j=finish(f+power*w,m+.5*power*w)
                gap=D[i,k,j]
                scope=(D[i,j,old]>200)&(gap>200)&s.n
                for name,gate in [('far',gap>2500),('near',gap<=2500),('g',k==6),('direct',k<6)]:
                    out[r,tag,power,name]=np.where(scope&gate,j,k)
    return out
if __name__=='__main__':summary33(assay33(co33))
