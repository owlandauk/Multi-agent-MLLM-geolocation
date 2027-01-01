from resolve import *
def terminal_check(ds):
    b=data(ds)
    f=evidence_bank(ds)
    r=info(ds,b,names(ds,b),LOOKAHEAD)
    out={}
    for rule in ('balanced','majority','strict'):
        z=corrected_bank(b,rules(f)[rule])
        stats=resample(ds,z,{'main':r})
        out[rule]=stats
        print(ds,rule,stats['main']['all5'],flush=True)
    return out
if __name__=='__main__':
    save('terminal_check.json',{ds:terminal_check(ds) for ds in [DEV]+TEST})
