#!/usr/bin/env python3
"""Reuse the tested container/restore implementation with R43's explicit roster."""
from eaimath.frontier43 import *

if __name__=='__main__':
    impl=script('204_package_round42')
    impl.ROOT=ROOT;impl.EVIDENCE=EVIDENCE;impl.RETAINED=RETAINED
    impl.A_ARMS=A_ARMS;impl.SNAPSHOTS=SNAPSHOTS
    impl.B_ARMS=(*B_ARMS,*(n for n in RETAINED if n.startswith('b_')))
    impl.main()
