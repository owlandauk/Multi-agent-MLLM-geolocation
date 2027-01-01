from neighbors30 import *
from option29 import *
def covariates(b):
    i,a=b.i,b.a
    x=np.zeros(len(i),bool);s=visible(b,x,x)
    no,yes,prox,rival=neighbors30(b,s)
    certainty=1./(1.+(prox/200)**2)
    return dict(geo=certainty[:,6],med=certainty[i,a],support=certainty[:,:6].mean(1),
               disagreement=certainty[:,6]-certainty[i,a],polluted=no[:,:7].any(1)*1.,
               georeliable=yes[:,6]*1.,rel=yes[i,a]*1.,fraction=yes[:,:6].mean(1),
               broad=(prox[:,:6]<=750).mean(1),island=(prox[:,:6]<=25).mean(1))
def routes30(b,words,p,q,now,n):
    x=covariates(b)
    for name,w in x.items():
        w=w-w.mean()
        for gain in [.025,-.025]:
            yield name+str(gain),q+gain*w,now+gain*w,n
if __name__=='__main__':assess29(routes30)
