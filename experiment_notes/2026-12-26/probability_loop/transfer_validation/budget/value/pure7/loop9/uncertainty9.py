from bias import *
def relative(b,s):
    finish,m,f,mat,z,k=terms(s)
    i,D,a=s.i,s.D,s.a
    ok=z[4]
    out={}
    # A default regional answer should not drown out a rare and named mode.
    freq=popularity(s.cc)
    g=correction(s)
    loc=moments(prior9(b,s,25),s,'fine')
    city=(s.text&s.ok)
    ps=(s.D[:,:,:6]<750).sum(2)
    raw_city=(s.D[:,:,:6]<200).sum(2)
    U=1.-s.text[:,:6].mean(1)
    for tag,q in [('silent',~city),('fam',freq),('fam2',freq*(~city)),('fine',loc),('country',g),('both',loc+g),('cluster',((D<=25).sum(2)-1)/5)]:
        sign=1 if tag in ('fine','country','both') else -1
        w=(mat*(np.exp(sign*q[:,None])-1)).sum(2)
        q1=finish(f+w,m+w*.5)
        for label,rule in [('empty',U>=.5),('blank',~city[i,k]),('coarse',~s.spec[:,7]),('unc',~s.spec[i,k]),('all',i>=0)]:
            out[tag+label]=np.where(rule,q1,k)
    return out
if __name__=='__main__':
    y=screen9(relative)
    disp({k:v for k,v in y.items() if v[2].sum()>=10 or v.sum(1).min()>=0})
