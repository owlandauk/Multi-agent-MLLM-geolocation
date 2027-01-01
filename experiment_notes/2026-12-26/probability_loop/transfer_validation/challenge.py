"""New exploratory rules. Regional v1 is read-only. Same per-image actions."""
from diagnose import *
from dispatch import center,d

def medoid_columns(ds,b):
    # Only called for rows with paid names. No outcome is inspected.
    src={r['id']:r for r in archive().data[ds]['rows']}
    col=np.full(len(b['ids']),-1,int)
    for i in np.flatnonzero(b['refn']):
        r=src[b['ids'][i]]
        m=center(r['N'])
        col[i]=next((j for j,z in zip(N,r['N']) if z is m),-1)
    return col

def rule_masks(f):
    con=f['con'];a=f['av'];m=f['mv']
    return dict(balanced=rules(f)['balanced'],strict=rules(f)['strict'],relative=rules(f)['relative'],
           strong=con&(a>=5),strict_or_tie=con&((a>m)|((a==m)&(f['agree']>0)&(a>=4))),
           lead_or_street=con&(a>m),separated=con&(a>=4)&((a>m)|(f['am']>2500)),
           wider=con&(a>=4)&(a>=m)&((a>m)|(f['am']>2500)))

def resolve(b,f,col,local,abstain='never',street=False):
    bank=corrected_bank(b,local)
    con=f['con']
    assert np.all(col[con]>=0)
    # V3 returns M on every such row, by construction. The label-free index
    # is collected above. For evaluation only, ref supplies its hit vector.
    for j in (0,2):
        protect=(b['v_street']&(b['av']<=200)) if j and street else np.zeros(len(local),bool)
        if abstain=='never':m=np.zeros_like(con)
        elif abstain=='always':m=con
        elif abstain=='weak':m=f['av']<4
        elif abstain=='disagree':m=f['av']<f['mv']
        elif abstain=='coarse':m=~f['city']
        elif abstain=='no_local':m=(f['agree']==0)
        elif abstain=='no_name_support':m=(f['support']==0)
        elif abstain=='no_V':m=np.full(len(local),not j)
        elif abstain=='near':m=(f['am']<=2500)
        else:raise KeyError(abstain)
        m=m&con&~local&~protect
        bank['idx'][m,j]=col[m]
        bank['hit'][m,j]=b['ref'][m]
        guard=con&protect
        bank['idx'][guard,j]=V
        bank['hit'][guard,j]=b['v_hit'][guard]
    return bank

def screen():
    out=[]
    for ds,small in [('yfcc26k',True),(DEV,False),('yfcc4k',False),('yfcc26k',False)]:
        key,b,t,r,f=split(ds,small)
        col=medoid_columns(ds,b)
        for k,m in rule_masks(f).items():
            for a in ('never','always','weak','disagree','no_local','no_name_support','no_V','near'):
                z=resolve(b,f,col,m,a,k=='lead_or_street')
                h=hits(z,*r[-1])
                delta=h-b['ref']
                _,groups=np.unique(b['group'],return_inverse=True)
                count=np.zeros((groups.max()+1,5),int)
                np.add.at(count,groups,delta)
                from scipy.special import ndtr
                prob=ndtr(delta.sum(0)/np.sqrt((count**2).sum(0)))
                out.append(dict(ds=key,mask=k,return_to_M=a,mean_pp=pp(delta),approx=prob.prod(),
                             **{str(t):int(n) for t,n in zip(T,delta.sum(0))}))
        print(key,flush=True)
    with (DIR/'screen.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
if __name__=='__main__':
    verify()
    screen()
