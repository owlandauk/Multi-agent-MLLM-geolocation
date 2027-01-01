from relative19 import *
def controls(name):
    b,s,oldk,t=development(name)
    info=geoinfo(name)
    k=corroborate17(s,oldk,info.named)
    i,D,a=s.i,s.D,s.a
    finish,m,f,mat,z,old=terms(s)
    out={}
    text=np.where(s.ok,info.named,'')
    for count in ['named','precise']:
        w=propensity(s,text,count,5)*(text!='')
        delta=(mat*np.expm1(-.5*w[:,None])).sum(2)
        end=finish(f+delta,m+.5*delta)
        base=(D[i,k,end]>200)&(D[i,k,end]<=2500)&(D[i,old,end]>200)
        gates={'all':i>=0,'direct':k<6,'noV':k!=7,'distant':(D[i,k,end]>750),
        'coarse':~s.spec[:,7],'generic':~s.text[i,k],'city':s.spec[:,6],
        'noecho':(D[:,6,7]>200),'independent':~(s.spec[:,7]&(D[i,k,7]<200)),
        'known':s.text[i,end],'safe':~((D[i,k]<=2500)&(D[i,end]>2500)&s.ok).any(1),
        'one':(D[i,end,:6]<=750).any(1),'nog':k!=6,'positive':w[i,end]<w[i,k],
        'strong':s.spec[i,end],'mixed':(s.text[:,:6].sum(1)>=3)}
        for tag,v in gates.items():out[count,tag]=np.where(base&v,end,k)
    return quality(name,out,b,s,k)
if __name__=='__main__':inspect(controls)
