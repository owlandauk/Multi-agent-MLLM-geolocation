from locked32 import *
from potential32 import compact32
def switched():
    for idx,(b,x,t,p,q,now,n,simple,h) in enumerate(compact32()):
        prior=routes(b,q,n)
        revised=routes(b,q+.2*np.minimum(x[:,7]-x[:,4],0),n)
        yield b,t,h,prior,revised
def display(b,t,h,old,new,tag):
    i=b.i
    changes=h[i,t[new,i]]-h[i,t[old,i]]
    print(tag)
    for code in np.unique(old*4+new):
        a,b1=divmod(code,4)
        if a==b1:continue
        row=changes[old*4+new==code]
        if not np.any(row):continue
        print(a,b1,len(row),row.sum(0),abs(row).sum())
if __name__=='__main__':
    for j,args in enumerate(switched()):
        if j<3:display(*args,j)
    for ds in ('disjoint','remaining'):
        b=scoring(ds)
        with np.load(F32/ds/'arms.npz') as z:
            display(b,z['t111'],b.hit,routes(b,z['qprevious'],z['nprevious']),routes(b,z['q111'],z['n111']),ds)
