from fresh17 import *
from gaz import geo

def signals(b,s,info):
    i,D,a=s.i,s.D,s.a
    ok=s.ok.copy();ok[:,7]&=s.spec[:,7]
    keys=np.where(s.v[:,None],info.keys,'')
    text=np.where(ok,info.named,'')
    d=geo(np.where(s.ok[:,:,None],b.P,np.nan)[:,:,None],np.where(s.v[:,None,None],info.pts,np.nan)[:,None])
    d=np.nan_to_num(d,nan=1e6)
    word=(text[:,:,None]==keys[:,None,:])&(text[:,:,None]!='')
    named=(text[:,:,None]!='')&(keys[:,None,:]!='')
    distinctive=(d<=200)&~word&named
    corroborated=(d<=200)&word
    near=(d<=200)
    fresh,_=detail(s,text)
    idx=np.arange(14)[None,:]
    positive=fresh.any(2)&(idx>=6)
    for tag,m in [('novel',distinctive),('same',corroborated),('near',near)]:
        for j in range(3):
            yield tag+str(j),m[:,:,j]&ok
        yield tag+'any',m.any(2)&ok
    yield 'fresh',positive
    yield 'alt',positive|distinctive.any(2)&ok
    yield 'paired',positive&(d.min(2)<=750)
    yield 'text',word.any(2)&ok
    yield 'literal',word[:,:,1]&ok
    yield 'strict',positive&word.any(2)
    yield 'altgeo',positive|((idx>=6)&distinctive.any(2)&ok)
def run(name):
    b,s,k,t=development(name)
    info=geoinfo(name)
    finish,m,f,mat,z,old=terms(s)
    i,D,a=s.i,s.D,s.a
    out={}
    for tag,group in signals(b,s,info):
        delta=(mat*(.5*group)[:,None]).sum(2)
        end=finish(f+delta,m+.5*delta)
        for tier,band in [('far',D[i,k,end]>2500),('near',(D[i,k,end]>200)&(D[i,k,end]<=2500))]:
            use=band&(D[i,old,end]>200)
            out[tag,tier]=np.where(use,end,k)
    return quality(name,out,b,s,k)
if __name__=='__main__':inspect(run)
