from duplicate17 import *

def intervals(s,names):
    D=s.D
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    word=(names[:,:,None]==names[:,None,:])&(names[:,:,None]!='')
    same=(s.cc[:,:,None]==s.cc[:,None,:])&(s.cc[:,:,None]!=0)
    local=D<=200
    cross=(np.arange(14)<6)[:,None]!=(np.arange(14)<6)[None,:]
    both=ok[:,:,None]&ok[:,None,:]&cross
    for name,pairs in [('word',word&same),('country',same&~local),('exact',D<1),('local',local),
                       ('fresh',local&~word),('two',local&word),('specific',local&s.text[:,None,:])]:
        group=(pairs&both).any(2)
        yield name,group
def experiment(name):
    b,s,k,t=development(name)
    names=np.where(s.ok,geoinfo(name).named,'')
    finish,m,f,mat,z,old=terms(s)
    i,D,a=s.i,s.D,s.a
    out={}
    for tag,pair in intervals(s,names):
        for weight in [-.5,.5,1.]:
            factor=1+weight*pair
            delta=(mat*(factor[:,None]-1)).sum(2)
            end=finish(f+delta,m+.5*delta)
            for label,gate in [('far',D[i,k,end]>2500),('regional',(D[i,k,end]>200)&(D[i,k,end]<=2500))]:
                use=gate&(D[i,old,end]>200)
                out[tag,weight,label]=np.where(use,end,k)
    return quality(name,out,b,s,k)
if __name__=='__main__':inspect(experiment)
