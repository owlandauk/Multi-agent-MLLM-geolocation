"""Constrain expected fine-scale losses by explicit local posterior kernels."""
from caps49 import *
def propose(s,old,restrict='credible'):
    x=s.x.copy();w=s.weights.copy()
    w[:,12:19]*=s.r.s.spec[:,[6,9,10,11,12,13,7]]
    for sl in s.fam:w[:,sl]/=w[:,sl].sum(1,keepdims=True).clip(1)
    x[w<=0]=np.nan
    d=geo(old[:,None],x)
    row,q=map(np.concatenate,zip(*offers(old,x,d)))
    shift=geo(old[row],q)
    y=np.nan_to_num(geo(q[:,None],x[row]),nan=1.e7)
    before=np.nan_to_num(d[row],nan=1.e7)
    def score(r,sd):
        delta=expit((r-y)/sd)-expit((r-before)/sd)
        return (delta*w[row]).sum(1)
    def keep(r):return ~((y>r)&(before<=r)).any(1)
    def increase(r):return ((y<=r)&(before>r)).any(1)
    regional=score(200,24)+score(750,60)+score(2500,120)
    local=score(25,10)
    fine=score(1,2)
    protected=keep(200)&keep(750)&keep(2500)&keep(25)
    precise=(w[:,12:]>0)&(d[:,12:]<=25)
    blank=~precise.any(1)
    use=protected&blank[row]&(shift<=25)&(shift>0)&increase(200)
    # Smooth kernels estimate a distribution of truth near each witness.
    # A direct coordinate has substantially less than street-level precision.
    util=regional+.2*local+.05*fine
    guards=dict(positive=util>0,credible=util>np.maximum(.05*shift/25,0),
                no_street=(util>0)&keep(1),
                assent=(util>0)&(local>=0))
    def select(gate):
        best=np.zeros(len(old))
        np.maximum.at(best,row[gate],util[gate])
        good=gate&(best[row]==util)
        sel=np.full(len(old),len(row),int)
        np.minimum.at(sel,row[good],np.flatnonzero(good))
        move=sel<len(row)
        new=old.copy();new[move]=q[sel[move]]
        return new
    return {k:select(use&mask) for k,mask in guards.items() if not restrict or k==restrict}

def inspect(ds):
    b=source(ds)[0];m=solve(ds,plan(ds))
    s,x,old=base(ds,m)
    old=accept(s,old,starting_point(ds))[0]
    for k,q in propose(s,old,None).items():
        h=hits(ds,q)-hits(ds,old)
        print(ds,k,'changes',sum(geo(q,old)>0),'net',h.sum(0),'fix/break',int(sum(h[:,2]>0)),int(sum(h[:,2]<0)),flush=True)
if __name__=='__main__':
    for ds in sets:inspect(ds)
