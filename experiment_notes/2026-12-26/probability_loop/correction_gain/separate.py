from paired_policy import *

def compare_stages(ds):
    b=data(ds)
    nm=names(ds,b)
    variants={k:info(ds,b,nm,Sequential(strength=k)) for k in ('fixed','raw','split','light','dispersion','agreement','conflict')}
    rows=[]
    def record(label,q,x0,x1):
        r=schedule_scores(ds,b,q,x0,x1)[-1]
        z=summary(ds,b,r)
        rows.append(dict(ds=ds,policy=label,pp=z['pp'],**{str(t):x for t,x in zip(T,z['net'])}))
    fixed,raw=variants['fixed'],variants['raw']
    for k,item in variants.items():
        record(k+'_V',item[0],*fixed[1:3])
        record(k+'_X',fixed[0],*item[1:3])
    for key,mask in [('n',nm['paid']),('noN',~nm['paid']),('near',nm['near']),('unverified',nm['paid']&~nm['near']),
                     ('no_city',~b['city']),('city',b['city']),('sparse',(b['dist']<=200).sum(1)<=2)]:
        record(key,*[np.where(mask,a,z) for a,z in zip(fixed[:3],raw[:3])])
    return rows

if __name__=='__main__':
    rows=[compare_stages(ds) for ds in [DEV]+TEST]
    dump_csv('separate.csv',sum(rows,[]))
    for group in zip(*rows):
        print(group[0]['policy'],*[','.join(str(r[str(t)]) for t in T) for r in group])
