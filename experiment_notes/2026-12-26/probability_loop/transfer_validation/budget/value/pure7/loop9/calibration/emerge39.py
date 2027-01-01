from contrast39 import *
def emerge(b,s,k,w,inputs,g,old,pts,wt,match):
    i,D,a=s.i,s.D,s.a
    valid=layers(s)[4]
    point=points37(b,inputs,g)[i,old]
    gap=geo(point[:,None],pts)
    dp=geo(np.where(valid[:,:,None],b.P,np.nan)[:,:,None],pts[:,None])
    existing=geo(point[:,None],np.where(valid[:,:,None],b.P,np.nan))
    dp=np.nan_to_num(dp,nan=1e6)
    active=s.v&~s.spec[:,7]
    near=geo(pts[:,0],pts[:,1])<=750
    out={}
    for col in (0,1):
        dist=gap[:,col];d=dp[:,:,col]
        def gain(r):return (d<=r).sum(1)-(existing<=r).sum(1)
        def safe(r):return ~((existing<=r)&(d>r)).any(1)
        count=(d[:,:6]<200).sum(1)
        for tag,scope in [('close',(dist>25)&(dist<=200)),('local',(dist>200)&(dist<=750)),('region',(dist>750)&(dist<=2500)),('far',dist>2500)]:
            for name,signal in [('all',i>=0),('g',k==6),('raw',k<6),('other',near),('support',count>0),('city',gain(200)>0),('multi',count>=2),('weak',~s.text[i,k]),('country',match[:,col]>.6),('exclusive',count==0),('strict',wt[:,col]>=.8)]:
                rule=scope&active&signal&(wt[:,col]>0)
                for key,gate in [('all',i>=0),('preserve',safe(2500)&safe(750)),('geo',gain(750)>=0),('med',safe(2500)&(k<6))]:
                    out[col,tag,name,key]=np.where(rule&gate,27+col,old)
    return out
if __name__=='__main__':
    y=evalcity(emerge);review39(y)
    for k,v in sorted(y.items(),key=lambda z:-min(z[1][2].sum(),z[1][3:].sum()))[:5]:
        print(k,v[:2].sum(1),v[2],v[3:].sum(0))
