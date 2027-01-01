from headroom25 import *
def split27():
    src=cohort7('original')
    groups=src.group
    u,inv,count=np.unique(groups,return_inverse=True,return_counts=True)
    other=np.concatenate([cohort7(ds).group for ds in [*DEV[:2],'remaining']])
    clear=~np.isin(groups,other)
    return {'other':~clear,'repeating':clear&(count[inv]>1),'single':clear&(count[inv]==1),'all':src.i>=0}
def summaries(ds):
    src=cohort7(ds)
    b,s,k,t,m=current24(ds); i=b.i
    p,u,_=forecast(ds);post=updated(src,p)
    q,now,n=route22(src,post,u)
    simple=immediate(src,True,True)+5*first_wave(src)
    r=b.hit[i,k]
    h=b.hit[i,simulate(b,t,simple,n)]
    l=b.hit[i,simulate(b,t,now,n)]
    support=(s.D[i,b.a,:6]<=200).sum(1)
    bands=np.array([b.paid,s.spec[:,6],s.text[:,6],support<=1,support>=4,(s.D[i,b.a,6]<200),s.spec[:,7],s.n])
    for key,j in (split27() if ds=='original' else {'all':i>=0}).items():
        print(ds,key,j.sum(),np.round(100*bands[:,j].mean(1),1),'to8',(r-b.med)[j].sum(0),'plan',(r-h)[j].sum(),(r-l)[j].sum())
if __name__=='__main__':
    for ds in ['original','remaining','disjoint']:summaries(ds)
