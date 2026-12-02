"""Run retained CPU regressions; old unpartitioned fake API is superseded."""
import json,unittest
from pathlib import Path
root=Path(__file__).resolve().parent
suite=unittest.TestSuite(unittest.TestLoader().loadTestsFromName(name) for name in
    ('test_full_eval','test_disjoint_eval','test_partitions','test_partition_integration'))
def cases(suite):
 for item in suite:
  if isinstance(item,unittest.TestSuite):yield from cases(item)
  else:yield item
items=[];excluded=[]
for case in cases(suite):
 if case.id().endswith('.test_lmms_adapter_filters_before_request_construction'):
  excluded.append(case.id());continue
 items.append(case)
result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(items))
print(json.dumps({'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'excluded_obsolete_unpartitioned_API_fixture':excluded}))
raise SystemExit(not result.wasSuccessful())
