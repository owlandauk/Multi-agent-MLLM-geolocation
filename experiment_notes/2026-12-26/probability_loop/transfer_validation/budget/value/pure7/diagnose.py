from archive import *
def probe(b):
    i,D,a,k=b.i,b.D,b.a,b.old
    def mask(s,m):
        diff=b.ref-b.seven
        return np.r_[m.sum(),diff[m].sum(0),abs(diff[m]).sum(0)]
    dist=D[i,a,k]
    z={'all':mask('',i>=0)}
    for j in ('G','V','N','direct'):
        z[j]=mask('',dict(G=k==6,V=k==7,N=k>=9,direct=k<6)[j])
    for u,v in zip([0,25,200,750,2500],[25,200,750,2500,1e6]):
        z[str(u)]=mask('',(dist>u)&(dist<=v))
    z['names']=mask('',b.paid)
    z['names_off']=mask('',~b.paid)
    return z
def summary():
    for name in DEV:
        b=read(name)
        print(name,len(b.i),b.nlim,'gap vs 8', (b.ref-b.med).sum(0))
        for k,r in probe(b).items():print(k,*r[:6], 'flips',*r[8:])
if __name__=='__main__':summary()
