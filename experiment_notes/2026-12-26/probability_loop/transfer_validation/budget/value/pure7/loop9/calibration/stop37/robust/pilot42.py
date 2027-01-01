from stress42 import *
def vary(ds):
    b=source(ds)[0]
    for fraction in [0,.01,.025,.05]:
        c=primary(ds,(fraction,None))
        a,o=controls42(ds,c)
        y=score(ds,a)
        keys=['five','eight','myopic','one_adv','simple','tight']
        z=bootstrap(y,b.group,keys)
        print(ds,fraction,'joint',round((z[:,:2]>0).all((1,2)).mean(),4),
              'vs8',(y['plan']-y['eight']).sum(0),'net',[(y['plan']-y[k]).sum().item() for k in keys[2:]],
              'pred,obs',round(predicted(b,c,a['plan'],o,c.prices).mean(),5),round((y['plan']-y['stop']).mean(),5),flush=True)
if __name__=='__main__':
    for ds in sets:vary(ds)
