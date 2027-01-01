from locked34 import *
def changes(ds):
    src=cohort7(ds)
    b=scoring(ds)
    with np.load(F34/ds/'arms.npz') as z:
        def mask(key):return routes(src,z['q'+key],z['n'+key])
        old,new=mask('previous'),mask('111')
        h=z['t111']
        before=b.hit[b.i,z['tprevious'][old,b.i]]
        after=b.hit[b.i,h[new,b.i]]
    print(ds,'changes',int((old//2!=new//2).sum()),int((old%2!=new%2).sum()),int((z['tprevious'][old,b.i]!=h[new,b.i]).sum()),
          'fixes',np.maximum(after-before,0).sum(0),np.minimum(after-before,0).sum(0),flush=True)
if __name__=='__main__':
    for ds in ALL:changes(ds)
