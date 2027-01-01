"""Count-only comparison using prefixes of recorded name samples, with no V."""
from mixfive53 import check,sets
if __name__=='__main__':
    for ds in sets:
        check(ds,[(1,2,3,6,9),(0,1,2,6,9),(0,1,6,9,10),(1,2,6,9,10)])
