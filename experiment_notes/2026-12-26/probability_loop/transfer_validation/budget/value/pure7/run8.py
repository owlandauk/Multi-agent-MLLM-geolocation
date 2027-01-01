from lock8 import *
import bootstrap7 as boot
def execute(name):
    run8(name)
    boot.DEST=NEW
    boot.run(name)
    def values(root):
        with np.load(root/name/'boot.npz') as z:
            return dict(zip(z['keys'],z['d'].transpose(1,0,2)))
    a,b=values(FOLDER),values(NEW)
    for k in ['7','8','B11']:assert np.array_equal(a[k],b[k])
    with np.load(NEW/name/'arms.npz') as z:pilot_mask=z['mask']
    b=cohort7(name)
    _,g=np.unique(b.group,return_inverse=True)
    rng=np.random.default_rng(30001228)
    ng=int(g.max()+1)
    for j in range(4000):
        m=np.bincount(rng.integers(ng,size=ng),minlength=ng)[g]
        assert m[pilot_mask].sum()<=round(b.vlim*int(m.sum())/len(g))
if __name__=='__main__':execute(sys.argv[1])
