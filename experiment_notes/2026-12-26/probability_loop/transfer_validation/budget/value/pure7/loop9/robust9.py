from specific import *
def stage9(b,s,sl=True,dst=True,typ='silent'):
    finish,m,f,mat,z,k=terms(s,sl,dst)
    i,D,a=s.i,s.D,s.a
    silence=~s.text[i,k]
    weight=-1.*(~s.text)
    if typ=='prior':weight+=moments(prior9(b,s,25),s,'fine')
    if typ=='country':weight+=correction(s)
    w=(mat*(np.exp(weight[:,None])-1)).sum(2)
    mid=m+.5*w
    far=f+w
    j=np.where(silence,finish(far,mid),k)
    return j,mid,far,z

def local9(s,k,m,f,z,mode='joint',restore='none'):
    i,D,a=s.i,s.D,s.a
    valid=z[4]
    w={'joint':m+f,'mid':m,'far':f}[mode]
    cand=np.where(valid&(D[i,k]<=750),w,-1e8).argmax(1)
    replace=~s.spec[i,k]&valid[i,cand]&(D[i,k,cand]>200)
    new=np.where(replace,cand,k)
    if restore=='none':return new
    for j in (6,7):
        good=replace&s.spec[:,j]&(D[i,cand,j]<=200)
        if restore=='text':good&=s.text[:,j]
        if restore=='city':good&=(~s.street if j==7 else True)
        if restore=='close':good&=(D[i,cand,j]<=25)
        new=np.where(good,j,new)
    return new

def test(b,s):
    out={}
    for typ in ['silent','prior','country']:
        args=stage9(b,s,typ=typ)
        for tag in ['joint','mid']:
            for restore in ['none','text','all','close']:
                out[typ+tag+restore]=local9(s,*args,tag,restore)
    return out
if __name__=='__main__':disp(screen9(test))
