from terminal import *
from joint import Joint,JointPlanner

def trial(ds,b,c,geo=None,scores=False):
    return route(ds,b,c,geo,scores,JointPlanner)

def explore():
    opts={'joint':Joint(),'no_local':Joint(local=0.),'no_info':Joint(info=0.),
          'no_echo':Joint(echo=0.),'discount':Joint(conflict=.02),
          'seek':Joint(conflict=-.02),'graph':Joint(graph=True),
          'no_SL':Joint(sl=False),'no_DST':Joint(dst=False),'no_plan':Joint(plan=False)}
    rows=[]
    for ds in [DEV]+TEST:
        b=data(ds)
        geo=graph_data(ds,b)
        for k,c in opts.items():
            r=trial(ds,b,c,geo)
            a=summary(ds,b,r)
            rows.append(dict(ds=ds,policy=k,pp=a['pp'],**{str(t):x for t,x in zip(T,a['net'])}))
            print(ds,k,a['net'],a['pp'])
    dump_csv('joint.csv',rows)

if __name__=='__main__':explore()
