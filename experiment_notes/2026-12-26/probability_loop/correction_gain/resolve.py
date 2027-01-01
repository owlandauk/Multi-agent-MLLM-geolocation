"""Regional tie-breaking among paid hypotheses. X is already gated off on these rows."""
from regional import *
def rules(f):
    a,m=f['av'],f['mv']
    con,city=f['con'],f['city']
    return {k:z&con for k,z in dict(majority=a>=4,strict=a>m,balanced=(a>=4)&(a>=m),
        mixed=np.where(city,a>m,a>=4),unanimous=a>=5,
        override=(a>=4)&((m<5)|~city),
        veto=(a>=4)&(f['support']==0),
        relative=(a>=4)&((a>m)|~city|(f['agree']>0)),
        match=(a>=4)&((a>m)|(f['agree']>0)),
        two=(a>=4)&(f['close']>=3)).items()}

def corrected_bank(b,mask,refine=True):
    # This bank is only used to score frozen decisions, including counterfactual
    # allocations in the cluster bootstrap. Mask uses C/G/N only.
    out=dict(b,hit=b['hit'].copy(),idx=b['idx'].copy())
    anchor=np.asarray(C)[b['anchor_col']]
    for j in (0,2):
        street=(b['v_street']&(b['av']<=200)) if j==2 and refine else np.zeros(len(mask),bool)
        col=np.where(street,V,anchor)
        out['idx'][mask,j]=col[mask]
        out['hit'][mask,j]=np.where(street[:,None],b['v_hit'],b['a_hit'])[mask]
    return out

def diagnose_terminal(ds):
    b=data(ds)
    f=evidence_bank(ds)
    r=info(ds,b,names(ds,b),LOOKAHEAD)[-1]
    rows=[]
    for rule,mask in rules(f).items():
        for fine in (True,False):
            t=corrected_bank(b,mask,fine)
            d=hits(t,*r)-b['ref']
            j=hits(t,*r)-hits(b,*r)
            _,ids=np.unique(b['group'],return_inverse=True)
            a=np.zeros((ids.max()+1,5),int)
            np.add.at(a,ids,d)
            rows.append(dict(ds=ds,policy=rule,fine=fine,n=int(mask.sum()),mean=pp(d),
              gained=int((j>0).sum()),lost=int((j<0).sum()),
              z=np.round((d.sum(0)/np.sqrt((a**2).sum(0))).min(),3),
              **{str(t):int(k) for t,k in zip(T,d.sum(0))}))
    return rows

if __name__=='__main__':
    rows=[diagnose_terminal(ds) for ds in [DEV]+TEST]
    dump_csv('resolution.csv',sum(rows,[]))
    for group in zip(*rows):
        print(group[0]['policy'],int(group[0]['fine']),*[','.join(str(r[str(t)]) for t in T)+'/'+str(r['z']) for r in group])
