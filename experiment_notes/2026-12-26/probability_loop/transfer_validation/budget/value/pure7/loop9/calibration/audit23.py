from locked23 import *
def paired(ds,folder=F23):
    with np.load(folder/ds/'boot.npz') as f:z=dict(zip(f['keys'],f['d'].transpose(1,0,2)))
    print(ds)
    for k in ['C11','previous','oldterm','oldplan','111','110','onlyplan','local','simple']:
        delta=z[k]-np.maximum(0,z['five'])
        print(k,round(np.mean(delta[1:].min(1)>1.e-9),5),metric(z[k]-z['C11']))
    for k in ['110','simple','local','oldterm','oldplan']:
        v=z['111']-z[k]
        print('vs',k,metric(v),round(np.mean(v[1:].mean(1)>1.e-9),4))
    delta=z['111']-np.maximum(0,z['five'])
    print('wins',np.round(np.mean(delta[1:]>1.e-9,0),4))
    print('looc',np.round([(z['111']-z[k])[0].mean() for k in ['011','101','110']],4))
    print('n',np.round(delta[0]*len(cohort7(ds).i)/100))
if __name__=='__main__':
    for ds in ALL:paired(ds)
