import bootstrap7 as boot
from confirm7 import *
def run(name):
    boot.DEST=FOLDER
    with np.load(FOLDER/name/'arms.npz') as z:assert str(z['model'])==stamp()
    boot.run(name)
    def values(root):
        with np.load(root/name/'boot.npz') as z:
            return dict(zip(z['keys'],z['d'].transpose(1,0,2)))
    a,b=values(DEST),values(FOLDER)
    for key in ('7','8','A11','old'):assert np.array_equal(a[key],b[key])
if __name__=='__main__':run(sys.argv[1])
