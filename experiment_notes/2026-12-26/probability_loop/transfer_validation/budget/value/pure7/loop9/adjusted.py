from defaults import *
def baseline(s,b):
    # local score; the correction C uses the same D table as the final action
    finish,m,f,mat,z,k=terms(s)
    effect=moments(prior9(b,s,25),s,'fine')-1.*(~s.text)
    delta=(mat*np.expm1(effect[:,None])).sum(2)
    mid=m+.5*delta
    far=f+delta
    def resolve(x):
        j=np.where(s.text[s.i,k],finish(f+x,m+x*.5),finish(far+x,mid+x*.5))
        return local9(s,j,mid+x*.5,far+x,z,'joint','all')
    return resolve,mat,z,k
def local_prior(b,s):
    i,D,a=s.i,s.D,s.a
    resolve,mat,z,k=baseline(s,b)
    core=resolve(0.)
    q=popularity(s.cc)
    out={'base':core}
    for r in [0,25,200,750]:
        c=s.cc if not r else prior9(b,s,r)
        # Compare probability of at least one mention to probability
        # of a repeated mention of the same place across draws.
        valid=s.ok[:,:6]
        same=(c[:,:6,None]==c[:,None,:6])&valid[:,None]
        dup=same.sum(2)
        for tag,h in [('same',dup>=3),('mass',dup/6),('single',1-1/dup.clip(1)),('weak',dup>=2),('strong',dup>=5)]:
            p,base,total=counts9(s,c,h)
            raw=p-base
            # Distinct clustered descriptions are stronger evidence
            # than one generic label with many correlated occurrences.
            scaled=(mat*np.expm1(raw[:,None])).sum(2)
            for label,g in [('all',i>=0),('no',~s.text[i,core]),('poor',s.text[:,:6].sum(1)<=3),('unc',~s.spec[:,7])]:
                out[str(r)+tag+label]=np.where(g,resolve(scaled),core)
    return out
if __name__=='__main__':
    y=screen9(local_prior)
    disp({k:v-y['base'] for k,v in y.items() if (v-y['base'])[:,4].min()>=-1 and (v-y['base'])[2,4]>=12})
