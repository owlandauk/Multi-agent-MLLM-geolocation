from value9 import *
def factorial9(name):
    b=cohort7(name)
    p,u,_=forecast(name);post=updated(b,p)
    i=b.i
    baseline=decide(visible(b))
    out={}
    for s,d in product([0,1],repeat=2):
        tag=str(s)+str(d)
        t=table(name,s,d)
        q,now,n=utility9(b,post,u,s,d,'novel',.5)
        for key,w in [('0',now),('1',q)]:out[tag+key]=score(b,simulate(b,t,w,n),baseline)
        if s*d:
            out['fixed']=score(b,t[2*b.v+b.paid,b.i],baseline)
    print(name,out['111'],out['110'],out['fixed'],flush=True)
    for m in range(3):
        y=np.mean([out[k[:m]+'1'+k[m:]]-out[k[:m]+'0'+k[m:]] for k in ['00','01','10','11']],0)
        print(m,y,y.sum(),flush=True)
if __name__=='__main__':
    for name in DEV:factorial9(name)
