"""Names are archived as a batch of five. Compare only complete purchases."""
from sample import *
if __name__=='__main__':
    for name in DEV:
        b=cohort7(name)
        s=visible(b)
        no=visible(b,b.v,np.zeros_like(b.paid))
        assert not no.ok[:,9:].any()
        print(name,score(b,decide(s),decide(no)))
