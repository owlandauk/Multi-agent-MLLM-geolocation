from trials37 import *
from gazetteer37 import access37
def review37():
    for j,(b,s,k,w,h,inputs) in enumerate(cases37(False)):
        i,D=s.i,s.D
        g=access37(DEV[j],b,s)
        a=g.places[i,k]
        raw=b.P[i,k].copy()
        snap=refine(b,s,k,inputs)>=14
        raw[snap]=inputs[1][i[snap],k[snap]]
        original=h[i,k].astype(int)
        assert np.array_equal(geo(raw,b.gt)[:,None]<=RADII,original)
        shift=geo(raw,a);reverse=g.pos[i,k]
        outside=reverse==0
        new=(geo(a,b.gt)[:,None]<=RADII).astype(int)
        print(DEV[j])
        for kind,rule in [('d',k<6),('g',k==6),('v',k==7),('n',k>=9)]:
            miss=outside&rule
            print(kind,'outside',miss.sum(),'old',original[miss].sum(0),'medoid',(h[i,s.a]-original)[miss].sum(0))
            print('change by distance',[(int(m.sum()),(new-original)[m].sum(0).tolist()) for m in [rule&(shift>0)&(shift<=25),rule&(shift>25)&(shift<=200),rule&(shift>200)&(shift<=2500),rule&(shift>2500)]])
if __name__=='__main__':review37()
