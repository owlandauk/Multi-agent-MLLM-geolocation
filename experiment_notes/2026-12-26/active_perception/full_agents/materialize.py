"""Use the pilot extractor on the full precommitted 7B input list."""
from jobs import OUT,jobs
from specialists import prepare
import numpy as np
prepare.sample=jobs
prepare.HERE=OUT
prepare.main()
for ds in ('im2gps3k','yfcc4k'):
    with np.load(OUT/(ds+'_paid.npz')) as x,np.load(OUT.parent/'specialists'/(ds+'_paid.npz')) as y:
        for k in y.files:np.testing.assert_array_equal(x[k][:108],y[k])
        print(ds,len(x['ids']))
