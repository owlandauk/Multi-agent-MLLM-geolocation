from inspect13 import *
def prediction(ds):
    b,s,k,t=current(ds)
    i,D,a=s.i,s.D,s.a
    initial=decide(s)
    old=choose(s)
    curr=final(b,s)
    alts=[initial,old,curr]
    for sl,dst in [(0,1),(1,0),(0,0)]:
        alts.append(final(b,s,sl,dst))
    hist=np.column_stack(alts)
    distance=D[i[:,None],hist,k[:,None]]
    out={}
    for j,key in enumerate(['init','old','current','noSL','noDST','none']):
        for tag,w in [('local',(distance[:,j]>25)&(distance[:,j]<=200)),('mid',(distance[:,j]>200)&(distance[:,j]<=2500)),('far',distance[:,j]>2500)]:
            v=hist[:,j]
            delta=b.hit[i,v]-b.hit[i,k]
            out[key+tag]=delta[w].sum(0)
    return out
if __name__=='__main__':
    data=[prediction(ds) for ds in DEV]
    disp({k:np.stack([r[k] for r in data]) for k in data[0]})
