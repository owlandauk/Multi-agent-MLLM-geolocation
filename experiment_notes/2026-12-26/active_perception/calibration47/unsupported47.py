"""Remote revisions caused by a query which supplies no direct regional evidence."""
from retain47 import *
def inspect(ds):
    s,x,old=base(ds,solve(ds,plan(ds)));r=s.r
    gates={k:(mask,p) for k,mask,p in guard(ds,s,x,old)}
    valid,stop=gates['no_paid_far']
    paid=s.x[:,13:]
    dd=geo(old[:,None],paid)
    d0=geo(stop[:,None],paid)
    da=geo(old[:,None],s.x[:,:13])
    db=geo(stop[:,None],s.x[:,:13])
    # V and N actions can indirectly support a new region outside the city radius.
    regional=(dd<=750).any(1)
    local=(d0<=200).any(1)
    backup=(da<=25).sum(1)>(db<=25).sum(1)
    d=hits(ds,stop)-hits(ds,old)
    print(ds,'baseline',d[valid].sum(0))
    for k,t in {'N':r.m==1,'V':r.m==2,'both':r.m==3,'outside':~regional,
                'defend':local,'not_backed':~backup,'farther':~(dd<=2500).any(1)}.items():
        print(k,int((valid&t).sum()),d[valid&t].sum(0))
if __name__=='__main__':
    for ds in sets:inspect(ds)
