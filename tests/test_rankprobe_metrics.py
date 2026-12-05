"""Paired corrections are not raw hits; a missed candidate is not 'rescued' by the reference."""
import unittest
from collections import Counter

from offchess.tactic_probe import _metrics, _observe


class TestRankprobeCounts(unittest.TestCase):
    def test_broken_fixed_and_coverage(self):
        counts = Counter()
        for raw, covered4, covered8, fix4, fix8 in (
            (True, True, True, False, False),   # destroyed hit
            (False, True, True, True, True),    # recovered from positions 2..4
            (False, False, True, False, True),  # recovered only from positions 5..8
            (False, False, False, False, False),
        ):
            _observe(counts, {'raw_bc_top1': {'correct': raw}, 'covered': {'4': covered4, '8': covered8},
                              'decisions': {k: {role: {'correct': ok} for role in ('bc','heads','wdl')}
                                            for k,ok in (('4',fix4),('8',fix8))}})
        report = _metrics(counts)
        self.assertEqual(report['raw_bc']['top1']['correct'], 1)
        self.assertEqual([report['raw_bc']['coverage'][k]['covered'] for k in ('4','8')], [2,3])
        for k, data in [('4',(1,1,0,1,4)), ('8',(2,1,1,2,4))]:
            for e in report['reranked'][k].values():
                self.assertEqual(tuple(e[x] for x in ('fixed','broken','net','correct','total')),data)
