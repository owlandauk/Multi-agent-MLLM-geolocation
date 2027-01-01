from rare28 import *
def local28(b,s,k,inputs,info):
    i,D,a=s.i,s.D,s.a
    valid,w,freq,rep,rarity,diff,unique=votes28(s,info.named)
    diag=D[i,k,:6]
    scope=(diag>200)&(diag<=750)&valid[:,:6]&(w[:,:6]!='')
    support=(w[:,:6]!=w[i,k,None])&(s.cc[:,:6]==s.cc[i,k,None])
    delta=rarity[:,:6]-rarity[i,k,None]
    fresh=unique[:,:6]-unique[i,k,None]
    small=(D[:,:6,:6]<=200).sum(2)
    point=geo(b.P[:,:6],inputs[1][:,:6])
    out={}
    for tag,flag in [('repeat',rep[:,:6]>=2),('multiple',small>=2),('real',point<=200),('specific',point<=25),('any',i[:,None]>=0)]:
        for name,gate in [('cross',support),('broad',rep[i,k,None]>1),('weak',~s.spec[:,7,None]),('common',freq[i,k,None]>len(i)*.05),('local',k[:,None]<6)]:
            guard=scope&flag&gate&(fresh>1.e-6)&(delta>0)
            for label,validity in [('full',guard),('delta',guard&(delta>1.)),('more',guard&(fresh>=.99))]:
                j=np.where(validity,fresh+delta,-1e8).argmax(1)
                out[tag,name,label]=np.where(validity[i,j],j,k)
    return out
if __name__=='__main__':
    y=screen28(local28)
    for k,v in sorted(y.items(),key=lambda z:-z[1][:,2].sum())[:6]:print(k,v[:2].sum(0),v[2:].sum(0))
