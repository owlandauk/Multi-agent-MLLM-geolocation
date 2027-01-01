from route_bellman import *
def compare(w,ds,**kw):
    a,o=run(ds,w,chunk=256,**kw)
    y=score(ds,a)
    return np.stack([(y['plan']-y[k]).sum(0) for k in ('myopic','simple','tight','eight','full')])
if __name__=='__main__':
    for kind in ['mixture','debiased','agreement']:
        for c in [.5,1.,2.]:
            for ev in ['move','reply']:
                z=np.stack([compare(world(ds,ev,c,kind=kind),ds) for ds in sets[:3]])
                print(kind,c,ev,'my',z[:,0].sum(1),'simple',z[:,1].sum(1),'tight',z[:,2].sum(1),'fine',z[:,4,0],flush=True)
