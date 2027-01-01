from robust import *
def experiment(s):
    z=layers(s)
    m,h,ex,country,fine,w,src,reg=z
    p,q,e=estimates(s,z,1,1)
    i,D,a,k=s.i,s.D,s.a,s.k
    near=(D[:,9:,6]<=200)|((D[:,9:,7]<=200)&s.spec[:,7,None])
    rep=(D[:,9:,9:]<=200).sum(2)
    wr=w.copy()
    wr[:,9:]*=1-.5*(rep>1)
    mid=((src+reg)*wr[:,None]).sum(2)+2*p+q
    wr[:,9:]=w[:,9:]*(1-.5*near)
    far=((src+2*reg)*wr[:,None]).sum(2)+4*country
    def guard(x,y):
        c=resolve(s,z,x,y,local=True)
        loss=(D[i,a,:6]<=750).sum(1)>(D[i,c,:6]<=750).sum(1)
        return np.where(~s.spec[i,c]&loss&(D[i,a,c]>200)&(D[i,a,c]<=2500),a,c)
    out={'base':guard(mid,far)}
    unk=s.ok[:,7]&~s.spec[:,7]
    h0=(1/(1+(D[:,:,7]/3000)**2))*unk[:,None]
    pref=(s.H>0)*s.H
    generic=s.spec[:,7,None]==False
    coarse=(D[:,:,7]<=2500)*unk[:,None]
    for tag,adj in [('continent',h0),('home',pref*generic),('hard',coarse),('soft',pref),
                    ('vague',s.H*unk[:,None]),('prior',country*unk[:,None]),('freq',popularity(s.cc))]:
        for r in [-2,2,4]:
            out[tag+str(r)]=guard(mid,far+r*adj)
    return out
if __name__=='__main__':
    y=gains(experiment)
    disp({k:v-y['base'] for k,v in y.items()})
