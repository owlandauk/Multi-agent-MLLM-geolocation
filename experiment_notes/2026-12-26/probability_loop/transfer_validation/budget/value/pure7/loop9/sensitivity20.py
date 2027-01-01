from jackknife20 import *
from paired16 import twocases
def instability(b):
    s=visible(b,np.zeros(len(b.i),bool),np.zeros(len(b.i),bool))
    k=final(b,s)
    d=[]
    for j in range(7):
        x=omit(s,j)
        d.append(final(b,x))
    alts=np.column_stack(d)
    gap=s.D[s.i[:,None],k[:,None],alts]
    return np.column_stack([(gap[:,:6]>r).mean(1) for r in [200,750,2500]]+[(gap[:,6]>r) for r in [200,750,2500]])
def prepare():
    dest=DATA/'jack20';dest.mkdir(exist_ok=True)
    for name,b,p,u,t,c in twocases():
        a=instability(b)
        np.savez(dest/(name+'.npz'),tie=b.tie,x=a)
        print(name,len(a),flush=True)
if __name__=='__main__':prepare()
