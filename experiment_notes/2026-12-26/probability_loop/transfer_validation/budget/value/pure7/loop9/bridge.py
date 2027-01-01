from defaults import *
def anchor9(b,s):
    i,D,a=s.i,s.D,s.a
    k=final(b,s)
    near=(D<=750)
    wide=(D<=2500)
    agree=near[i,k,:6].sum(1)
    other=wide[i,k,:6].sum(1)
    txt=s.text
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    spec=s.spec.copy();spec[:,:6]=True;spec&=ok
    raw=ok*(1-popularity(s.cc))
    out={'final':k}
    # Seek a point jointly supported by distant clusters.
    for title,w in [('raw',raw),('plain',ok*1.),('named',raw*(.5+.5*txt)),('supported',raw*(.5+.5*near[:,:,:6].any(2)))]:
        def score(t):
            return (t*w[:,None]).sum(2)
        coarse=score(wide)
        region=score(near)
        fine=score((D<=200))
        exact=score(D<=25)
        soft=score(1/(1+(D/2500)**2))
        for mode,utility in [('coarse',coarse),('joint',coarse+region+fine),('combined',coarse*2+region+fine+exact),('soft',coarse+soft)]:
            j=np.where(spec,utility+.0001*soft,-1e8).argmax(1)
            for tag,gate in [('no',~s.spec[i,k]),('weak',agree<=1),('few',other<=2),('all',i>=0)]:
                valid=gate&(D[i,j,k]>200)&(coarse[i,j]-coarse[i,k]>.5)
                out[title+mode+tag]=np.where(valid,j,k)
    return out
if __name__=='__main__':
    y=screen9(anchor9)
    disp({k:v-y['final'] for k,v in y.items() if ((v-y['final'])[:,4]>=0).all() and (v-y['final'])[2].sum()>=-10})
