from inspect13 import *
def profile(name):
    b,s,k,t=current(name);i=b.i
    v=s.v;n=s.n
    x=t[2*v+n,i]
    assert np.array_equal(x,k)
    print(name)
    for tag,on,off,gate in [('V',t[2+n.astype(int),i],t[n.astype(int),i],v),('N',t[2*v+1,i],t[2*v,i],n)]:
        delta=b.hit[i,on]-b.hit[i,off]
        for mask in [gate,~gate]:
            y=delta[mask]
            print(tag,mask.sum(),(y>0).sum(0),(y<0).sum(0),y.sum(0))
if __name__=='__main__':
    for name in ['original','disjoint','yfcc4k']:profile(name)
