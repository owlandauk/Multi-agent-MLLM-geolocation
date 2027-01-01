from contrast_bellman import *
if __name__=='__main__':
    for kind in ['blur','precision','strict','street','uncertain']:
        for ev in ['move','reply']:
            z=np.stack([compare(world(ds,ev,1.,kind=kind),ds) for ds in sets[:3]])
            print(kind,ev,'my',z[:,0].sum(1),'simple',z[:,1].sum(1),'tight',z[:,2].sum(1),'fine',z[:,4,0],flush=True)
