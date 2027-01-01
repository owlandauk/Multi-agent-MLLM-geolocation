from specific import *
def local9(s):
    k,m,f,z=targeted(s)
    i,D,a=s.i,s.D,s.a
    valid=z[4]
    no=~s.text[i,k]
    count=(D[:,:,:6]<200).sum(2)
    strong=((D[:,:,:6]<25)&s.text[:,None,:6]).sum(2)
    total=(D<200).sum(2)
    agree=((D<200)&s.spec[:,None]).sum(2)
    out={}
    for tag,w in [('mid',m),('broad',f),('n',count+.1*m),('joint',m+f),('total',total+.1*m),('text',strong+.1*m),('modal',m+count+agree+strong)]:
        for r in [750,1800,2500]:
            cand=np.where(valid&(D[i,k]<=r),w,-1e8).argmax(1)
            use=valid[i,cand]&(D[i,k,cand]>200)
            for label,gate in [('all',i>=0),('no',no),('unc',~s.spec[i,k]),('close',count[i,cand]>count[i,k]),('text',strong[i,cand]>strong[i,k])]:
                out[tag+str(r)+label]=np.where(use&gate,cand,k)
    return out
if __name__=='__main__':
    y=screen9(lambda b,s:local9(s))
    disp({k:v for k,v in y.items() if v[2].sum()>=65 and v[:,4].min()>=0 and v[1].sum()>=4 and v[0].sum()>=0})
