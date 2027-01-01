from locked27 import *
def aggregate(ds):
    with np.load(F27/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    print(ds)
    for k,j in [('111','previous'),('111','oldplan'),('111','oldterm'),('111','simple'),('111','local'),('onlyplan','C11')]:
        diff=z[k]-z[j]
        print(k,j,np.rint(diff[0]*len(cohort7(ds).i)/100).astype(int),metric(diff))
if __name__=='__main__':
    for ds in ALL:aggregate(ds)
