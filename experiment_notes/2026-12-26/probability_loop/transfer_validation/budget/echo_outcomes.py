"""Count actual correction and regression pairs at fixed cost on the archival split."""
from echo_route import archive, scores, allocate, np


def audit(ds, route='regional_rule'):
    b,v,p = archive(ds)
    ids = allocate(p,scores(b,v)[route],b['tie'])
    use_v = v[ids] & (b['v_city'][ids] | b['v_street'][ids])
    g = b['g_city'][ids]&b['g_valid'][ids]
    direct = b['xc'][ids].min(1)
    coded = np.minimum(np.where(g,b['xg'][ids],1e6), np.where(use_v,b['vx'][ids],1e6))
    far = (b['ax'][ids]>2500)&(b['ax'][ids]<1e5)
    stop = b['hit'][ids,2*v[ids]]
    old = b['hit'][ids,2*v[ids]+1]
    direct_x = b['x_hit'][ids]
    print(ds,route,len(ids),far.sum())
    for r in (200,2500):
        group = (direct<=r)*1 + 2*(coded<=r)
        for j in range(4):
            m = (group==j)&far
            def flips(hit):
                a = hit[m,4]-stop[m,4]
                return (int((a>0).sum()),int((a<0).sum()))
            print(r,j,m.sum(),flips(direct_x),flips(old),int(((direct_x[m,4]==0)&(stop[m,4]==0)).sum()))


if __name__ == '__main__':
    for dataset in ('yfcc4k','yfcc26k','im2gps3k'):
        audit(dataset)
