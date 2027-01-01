from bench import *
def actions(b,v):
    D,i,a=b.D,b.i,b.a
    u=b.idx[:,2*int(v)]
    w=b.idx[:,2*int(v)+1]
    ag=D[i,a,1]; ax=D[i,a,3]; gx=D[:,1,3]
    na=(D[i,a][:,C]<=200).sum(1)
    nx=(D[:,3,C]<=200).sum(1)
    region=b.city&(ag>200)
    local=b.city&(ag<=200)
    eq=b.eligible[:,int(v)]
    j=b.el
    fast=(ag<=25)&b.city&(na>=5)
    score=np.where(region,5.,np.where(fast,4.,np.where(~b.city&(na<=1),3.,np.where(~b.city,1.,2.))))+.05*(b.x1 if v else b.x0)
    return u,w,score,[
       ('protect',local&(u==1)&(gx>25),u),
       ('protectA',local&(u==1)&(ax>25),u),
       ('mid',region&(ag<=500)&(na>=4)&(w==1),a),
       ('midstop',region&(ag<=500)&(na>=4)&(u==1),a),
       ('support',region&(nx>0)&(ax>200),3),
       ('support+',region&(nx>=na)&(ax>200),3),
       ('agreeB',region&(D[:,0,3]<=200)&(ax>200),3),
       ('closeB',region&(D[:,0,3]<=25)&(ax>200),3),
       ('extra',region&(gx<=200)&(ax>200),3),
       ('extraA',region&(gx<=500)&(ax>200),3),
       ('extraV',(D[:,2,3]<=200)&(ax>200)&v&(b.vn|b.street),3),
       ('city',region&(gx<=25)&(ax>200),1),
       ('nc',~b.city&(nx>=na)&(ax>200),3),
       ('near',region&(ax<=500)&(ax>200),3),
       ('con',b.con&(na>=2),a)]
def trials(b):
    pack=[actions(b,v) for v in [0,1]]
    i=b.i
    score=np.where(b.v,pack[1][2],pack[0][2])
    s={}
    for p in (1.,.8,.7,.6,.5,.4):
        x=select(b,score,p)
        k=np.where(x,b.yes,b.no)
        s[str(p)]=summary(b,b.labels[i,k])[0]
    x=select(b,score,.6)
    k=np.where(x,b.yes,b.no)
    for (name,m0,j0),(_,m1,j1) in zip(pack[0][3],pack[1][3]):
        use={'con':True,'midstop':~x}.get(name,x)
        w=np.where(np.where(b.v,m1,m0)&use,j0,k)
        s[name]=(b.labels[i,w]-b.labels[i,k]).sum(0)
    return s
if __name__=='__main__':
    ss=[trials(read(ds)) for ds in DS]
    for key in ss[0]:print(key,*[s[key].tolist() for s in ss])
