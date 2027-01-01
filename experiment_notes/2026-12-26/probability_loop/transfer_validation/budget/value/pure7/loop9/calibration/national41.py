from country41 import *
def characteristic(b,s,metadata):
    bank=nationbank('lookup')
    ids=metadata.claims
    primary=bank.centers[ids]
    weight=bank.weights[ids]
    xyz=embed(np.where(s.ok[:,:,None],b.P,np.nan))
    dot=np.einsum('ijk,ijlk->ijl',np.nan_to_num(xyz),primary)
    def mass(r):return ((dot>=np.cos(r/6371))[:,:,:,None]*weight).sum(2)
    a,b0,c=mass(200),mass(750),mass(2500)
    return dict(local=a[:,:,1],regional=b0[:,:,1],broad=c[:,:,1],size=b0[:,:,2],flat=b0[:,:,0],
                dense=a[:,:,2],outside=(c[:,:,1]<.05)*1.,extreme=(a[:,:,1]<.01)*1.,diff=c[:,:,1]-a[:,:,1])
def scan41(b,s,k,w,inputs,g,old,metadata):
    i,D,a=s.i,s.D,s.a
    finish,m,f,mat,z,oldx=terms(s)
    out={}
    for tag,v in characteristic(b,s,metadata).items():
        v=v*(metadata.claims!=0)*z[4]
        for power in [.5,-.5]:
            delta=(mat*np.expm1(power*v[:,None])).sum(2)
            j=finish(f+delta,m+.5*delta)
            gap=D[i,j,k]
            ok=(gap>200)&(D[i,j,oldx]>200)
            for label,gate in [('far',gap>2500),('near',gap<=2500),('coarse',~s.spec[:,7]),
                                   ('distant',~s.spec[:,7]&(gap>2500)),('direct',k<6),('g',k==6)]:
                out[tag,power,label]=np.where(ok&gate,j,old)
    return out
if __name__=='__main__':review41(eval41(scan41))
