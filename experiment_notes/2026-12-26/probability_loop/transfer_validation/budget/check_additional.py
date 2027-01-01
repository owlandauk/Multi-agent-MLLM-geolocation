"""Verify acquisition callbacks on the complete and previously missing cohorts."""
import rel_check, cross_base
from additional26 import full,extra,ds,Reader

if __name__=='__main__':
    reader=Reader()
    for folder in (extra,full):
        cross_base.DIR=rel_check.DIR=folder
        rel_check.evaluate(ds,reader)
