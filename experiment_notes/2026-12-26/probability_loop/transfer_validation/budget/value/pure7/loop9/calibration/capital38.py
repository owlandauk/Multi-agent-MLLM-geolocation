from population38 import *
def rules38(b,s,k,w,inputs,g,old,lookup):
    i,D,a=s.i,s.D,s.a
    finish,m,f,mat,z,oldx=terms(s)
    tree,pop,ratio,cap=world()
    coords=np.where(s.ok[:,:,None],b.P,np.nan)
    shift=geo(coords,g)
    coords=np.where((shift<750)[:,:,None],g,coords)
    d,idx=tree.query(embed(np.nan_to_num(coords)),k=1)
    dist=cKDTree(tree.data[cap]).query(embed(np.nan_to_num(coords)),k=1)[0]*6371
    out={}
    for tag,v in [('all',cap[idx]),('tight',cap[idx]&(d*6371<25)),('named',cap[idx]&(shift<=750)),
                  ('near',dist<25),('region',dist<200),('metro',cap[idx]&(pop[idx]>1000000)),
                  ('center',cap[idx]&(ratio[idx]>.5)),('rare',cap[idx]&(pop[idx]<1000000))]:
        for power in [.25,.5]:
            adj=(mat*np.expm1(power*(v*z[4])[:,None])).sum(2)
            j=finish(f+adj,m+.5*adj)
            gap=D[i,k,j]
            ok=(gap>200)&(D[i,j,oldx]>200)&~s.spec[:,7]
            for label,gate in [('all',i>=0),('near',gap<=2500),('far',gap>2500),
                               ('direct',k<6),('g',k==6),('paid',s.v),('name',s.n),('new',v[i,j]),('protect',old<20)]:
                out[tag,power,label]=np.where(ok&gate,j,old)
    return out
if __name__=='__main__':
    y=assess38(rules38);rank37(y)
    for k,v in y.items():
        if k[0]=='all' and k[1]==.5:print(k,v[:2].sum(0),v[2],v[3:].sum(0))
