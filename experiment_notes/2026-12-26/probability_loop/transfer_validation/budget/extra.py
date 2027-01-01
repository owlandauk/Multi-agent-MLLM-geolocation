from budget_trial import *
def changes(b):
    pack=[actions(b,v) for v in [0,1]]
    i,D,a,v,h=b.i,b.D,b.a,b.v,b.labels
    score=np.where(v,pack[1][2],pack[0][2])
    x=select(b,score,.6)
    k=np.where(x,b.yes,b.no)
    Y=lambda j:h[i,j]
    ag=D[i,a,1]; ax=D[i,a,3]; gx=D[:,1,3]
    na=(D[i,a][:,C]<=200).sum(1)
    nk=(D[i,k][:,C]<=200).sum(1)
    nx=(D[:,3,C]<=200).sum(1)
    region=b.city&(ag>200)
    zz={}
    def test(name,m,j):
        zz[name]=(Y(j)-Y(k))[m].sum(0)
    for r in [25,200,750]:
        scores=(D[:,C][:,:,C]<=r).sum(2)
        sc=scores.max(1)
        w=np.asarray(C)[scores.argmax(1)]
        test('dens'+str(r),(k==a)&(sc>(D[i,a][:,C]<=r).sum(1)),w)
        test('street'+str(r),v&b.street&((D[:,2,C]<=r).sum(1)>=1)&(D[i,k,2]>200),2)
        test('v'+str(r),v&b.vn&((D[:,2,C]<=r).sum(1)>=1)&(D[i,k,2]>200),2)
        test('return'+str(r),v&(k==2)&(~b.street)&(na>=4)&(D[i,k,a]>r),a)
        test('veto'+str(r),v&(k==2)&(na>=4)&(D[i,k,a]>r),a)
        test('support'+str(r),x&region&(nx>=na)&(ax>200)&(D[i,k,3]>r)&(k!=2),3)
        test('alt'+str(r),x&region&(nx>nk)&(D[i,k,3]>r)&(k!=2),3)
        test('back'+str(r),x&region&(nx>=1)&(ax>200)&((D[:,3,C]<=r).sum(1)>=1)&(k!=2),3)
    test('allow',x&region&(nx>=na)&(ax>200)&(k!=2),3)
    test('local',x&~region&b.city&(nx>=na)&(ax>200)&(k!=2),3)
    test('avoid',x&~region&b.city&(k==3)&(ag>25),1)
    test('tiny',x&~region&b.city&(k==3)&(ag<=25)&(gx>25),1)
    test('densmid',(k==1)&(ag>200)&(na>nk),a)
    test('densmid2',(k==1)&(ag>200)&(na>=3),a)
    test('densmid3',(k==1)&(ag>200)&(na>=4),a)
    test('noback',(k==1)&(ag>200)&(nk==0),a)
    test('low',(k==1)&(ag>200)&(na<=2),a)
    test('x',(k==3)&(D[i,a,3]>200)&(nx==0),a)
    return zz
if __name__=='__main__':
    ss=[changes(read(ds)) for ds in DS[:3]]
    for key in ss[0]:print(key,*[s[key].tolist() for s in ss])
