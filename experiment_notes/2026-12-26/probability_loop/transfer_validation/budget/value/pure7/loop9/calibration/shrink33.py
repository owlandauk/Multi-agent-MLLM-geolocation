from potential32 import *
def controls(b,x,p,q,now,n):
    stable=x[:,7]-x[:,4]
    # Scale the discount with expected informativeness of the role affected.
    coarse=p[:,0]
    strong=p[:,2:].sum(1)
    vague=p[:,:2].sum(1)
    state=selector(b,p)['agree']
    for name,w in [('fixed',1.),('unexpected',strong),('coarse',coarse),('vague',vague),('agreement',1-state),
                   ('precise',1-coarse),('chance',1.-p[:,2]),('capacity',1.-p[:,3:5].sum(1)),
                   ('soft',vague+.5*strong),('risk',np.abs(stable))]:
        for label,contribution in [('down',np.minimum(stable,0)),('joint',stable)]:
            v=.2*contribution*w
            yield (name,label),q+v,now+v,n
if __name__=='__main__':test32(controls)
