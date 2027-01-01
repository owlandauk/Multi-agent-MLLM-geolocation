from dep_score import *
from dep_policy import regional, changes

def terminal(b,j,k,choice='regional'):
    mask=np.full(len(b.i),j,bool) if np.isscalar(j) else j
    use=np.full(len(b.i),k,bool) if np.isscalar(k) else k
    t=revised(b)[mask*2+use,b.i]
    if choice=='regional':t=regional(visible(b.D,mask,use),t,b.city,b.specific&mask)
    return t

def trial(b,j):
    return changes(*feat(b,j))

def prepare(b):
    h=b.hit;i=b.i
    b.s=terminal(b,b.v,False)
    b.k=terminal(b,b.v,True)
    b.start=h[i,b.s]
    b.delta=h[i,b.k]-b.start
    return b

def probe(b):
    b=prepare(b)
    r=old(b)
    base,state=trial(b,b.v)
    s7,s3=state['s7'],state['s3']
    g=state['ag']
    m=state['n']
    out={}
    for i in range(4):
        for j in range(4):
            keep=b.pool&(s7==i)&(s3==j)
            dx=b.delta
            out[str(i)+str(j)]=np.r_[keep.sum(),r['neutral'][keep].sum(),dx[keep].sum(0),abs(dx[keep]).sum()]
    return out
if __name__=='__main__':
    s=compare(probe)
    for k in s:
        print(k,*[list(map(int,np.r_[r[:2],r[2:7].sum(),r[6]].round())) for r in s[k].mean(1)])
