from names_first7 import *
def decide(s,sl=True,dst=True,mode='open'):
    finish,m,f,mat,z=stats(s,sl,dst)
    old=finish(f)
    i=s.i;D=s.D
    # Account for the tendency of the model to emit a country even for
    # widely dispersed samples. Each direct draw is a fractional observation.
    g=correction(s,750,sl)
    k=finish(f+(mat*(np.exp(g)-1)[:,None]).sum(2))
    if mode=='open':use=~s.spec[:,7]|s.n
    elif mode=='weak':use=~s.spec[:,7]|~s.text[:,6]
    elif mode=='lack':use=~s.spec[:,7]|~s.text[:,6]|s.n
    elif mode=='pair':use=~s.spec[:,7]|(s.n&~s.text[:,6])
    elif mode=='names':use=s.n
    elif mode=='vague':use=~s.spec[:,7]|(s.n&~s.text[:,7])
    elif mode=='contradict':use=~s.spec[:,7]|(s.n&(D[:,6,7]>750))
    elif mode=='agreement':use=~s.spec[:,7]|((D[:,6,7]>750)&~s.text[:,6])
    elif mode=='unresolved':use=~s.spec[:,7]|(s.n&((D[i,s.a,7]>750)|(D[:,6,7]>750)))
    elif mode=='loose':use=~s.spec[:,7]|(s.n&(s.conf[:,0]<.7))
    return np.where(use,k,old)
def variants(s):
    return {m:decide(s,mode=m) for m in ['open','weak','lack','pair','names','vague','contradict','agreement','unresolved','loose']}
if __name__=='__main__':screen(variants)
