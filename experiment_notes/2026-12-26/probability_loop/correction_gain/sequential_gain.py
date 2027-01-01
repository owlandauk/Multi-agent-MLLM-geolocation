"""One policy across datasets. Name samples are queried on the original gate only."""
from adaptive import AdaptivePlanner,Variant,dataclass,np

@dataclass(frozen=True)
class Sequential(Variant):
    protect:str='posterior'
    adjustment:float=.05
    source:str='absent'
    independent:bool=False
    regularization:float=1.
    regional:bool=False
    sl_unresolved:bool=False

class SequentialPlanner(AdaptivePlanner):
    def initial(self,e,nm):
        q,s=super().initial(e)
        o=self.opt
        # Average two V acquisition values. X still conditions on regularised
        # opinions. This is equivalent to averaging over a reliability switch.
        if o.sl and (o.regularization!=1. or o.sl_unresolved):
            from dataclasses import replace
            direct,_=AdaptivePlanner(replace(o,sl=False)).initial(e)
            q=o.regularization*q+(1-o.regularization)*direct
            if o.sl_unresolved:
                # The distant name cluster is already supported. Avoid adding
                # another pseudo-count prior to the V acquisition score.
                q=np.where(nm['consensus'],direct,q)
        n=nm['nn']
        if o.source=='absent':gap=nm['paid']&~nm['near']
        elif o.source=='none':gap=nm['paid']&(nm['ng']==0)
        elif o.source=='all':gap=nm['paid']
        elif o.source=='tie':gap=nm['paid']&(nm['na']>=nm['ng'])
        elif o.source=='valid':gap=(n>0)&~nm['near']
        elif o.source=='country':gap=nm['paid']&~e.city
        else:raise KeyError(o.source)
        # Negative evidence is weaker if few of the five geocodes are valid.
        w=np.where(n>0,n/(n+2.),0.) if o.independent and o.sl else (n>0 if o.independent else 1.)
        return q-o.adjustment*gap*w,s


CANDIDATE=Sequential(protect="majority",regularization=.75)
LOOKAHEAD=Sequential(protect="majority",regularization=.75,feedback=False)

REGIONAL=Sequential(protect="majority",regularization=.75,feedback=False,
                    regional=True,sl_unresolved=True)
