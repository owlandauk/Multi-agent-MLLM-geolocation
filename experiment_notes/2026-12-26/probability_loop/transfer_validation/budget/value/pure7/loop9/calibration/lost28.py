from headroom25 import *
def lost(ds):
 b,s,k,_,_=current24(ds); i=s.i
 valid=layers(s)[4]
 support=(b.hit[:,:14,2]>0)&valid
 j=np.where(k>=14,k-14,k)
 bad=(b.hit[i,k,2]==0)&support.any(1)
 names=np.where(valid,geoinfo(ds).named,'')
 repeated=(names[:,None]==names[:,:,None])&(names[:,None]!='')&valid[:,None]
 oldvotes=((s.D[i,j]<=200)&valid).sum(1)
 families=np.column_stack([support[:,:6].any(1),support[:,6:8],support[:,9:].any(1)])
 only=families.sum(1)==1
 oldname=repeated[i,j].sum(1)
 gap=s.D[i,j]
 minsep=np.where(support,gap,np.inf).min(1)
 print(ds,'miss',bad.sum(),'correct ballots 1 to 5+',np.bincount(support.sum(1)[bad].clip(0,5)),'sole source',families[bad&only].sum(0),'multi',sum(bad&~only))
 print('distance',np.bincount(np.searchsorted([25,200,750,2500],minsep[bad])),'overruled by duplicates',sum(bad&(oldname>=2)))
 for label,x in [('only D',bad&only&families[:,0]),('single',bad&(support.sum(1)==1)),('multi',bad&~only)]:
    print(label,x.sum(),np.bincount(oldvotes[x].clip(0,5)),(oldname[x]>=2).sum(),np.bincount(np.searchsorted([5,6,7],j[x])))
if __name__=='__main__':
 for ds in [*DEV,'disjoint']:lost(ds)
