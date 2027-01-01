from trials38 import *
from locked38 import *
def local39(b,s,w,opt):
    pass
def candidates39():
    for idx,(b,s,k,w,inputs,g,old,h,info) in enumerate(cases38(False)):
        i=s.i
        end=revise38(s,old,central38(b,s,g))
        y=h[i,end];point=points37(b,inputs,g)[i,end]
        lex=access37(DEV[idx],b,s).places
        print(DEV[idx])
        for z,mask in [('coarseV',s.v&~s.spec[:,7]),('specificV',s.spec[:,7]),('coarseG',~s.spec[:,6])]:
            key=6 if z=='coarseG' else 7
            alt=lex[:,key]
            gap=geo(point,alt)
            good=mask&np.isfinite(gap)
            dh=(geo(alt,b.gt)[:,None]<=RADII)-y
            print(z,'n',mask.sum(),good.sum(),[(int(m.sum()),dh[m].sum(0).tolist()) for m in [good&(gap>25)&(gap<=200),good&(gap>200)&(gap<=750),good&(gap>750)]])
if __name__=='__main__':candidates39()
