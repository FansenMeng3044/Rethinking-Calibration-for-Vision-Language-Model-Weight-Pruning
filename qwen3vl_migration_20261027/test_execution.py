import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from artifacts import write_new
from controller import idle,job_id,completed,budget,WEIGHT_BYTES,MASK_BYTES
from generation import trim_answer,eval_messages,prepared_rows


class ExecutionTests(unittest.TestCase):
    def test_no_utilization_idle_shortcut(self):
        snap={'cards':{'uuid':dict(name='NVIDIA A100-SXM4-80GB',total_mib=81920,used_mib=2,pids=[])}}
        idle(snap,'uuid')
        for used,pids in [(0,[42]),(719,[]),(256,[])]:
            bad=copy.deepcopy(snap);bad['cards']['uuid'].update(used_mib=used,pids=pids)
            with self.assertRaisesRegex(ValueError,'idle'):idle(bad,'uuid')

    def test_scope_and_names(self):
        names={job_id('formal',s,v) for s in ('mmbench','mmmu','okvqa','chartqa')
               for v in ('atv_joint','tamp_joint','separate_atv','separate_tamp')}
        self.assertEqual(len(names),16)
        self.assertTrue(all('_n128_' in n and '_ar50_' in n for n in names))
        with self.assertRaises(ValueError):job_id('formal','mmbench','wanda')
        with self.assertRaises(ValueError):job_id('smoke','mmmu','atv_joint')

    def test_stop_and_prompts(self):
        self.assertEqual(trim_answer(' B\n\nmore ASSISTANT:', ['ASSISTANT:','\n\n']),'B')
        row={'images':[{}], 'prompt':'<image 1> Answer?'}
        protocol={'interleave_visuals':False,'system_prompt':'You are a helpful assistant.'}
        m=eval_messages(row,protocol)
        self.assertEqual(m[1]['content'],[{'type':'image'},{'type':'text','text':'<image 1> Answer?'}])
        self.assertEqual(len(m),2) # no assistant gold answer in evaluation

    def test_incomplete_or_tampered_done_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.assertFalse(completed(p))
            write_new(p/'exit.json',{'exit_code':1});write_new(p/'.done',{'artifacts':{}})
            with self.assertRaisesRegex(ValueError,'Nonzero'):completed(p)

    def test_budget_zero_fixed_reserve_but_real_writes_required(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/'run';(run/'assignments').mkdir(parents=True)
            write_new(run/'assignments/a.json',dict(job_id='a',kind='formal',host='112'))
            with patch('controller.shutil.disk_usage',return_value=type('Disk',(),{'free':1})()):
                with self.assertRaisesRegex(ValueError,'writes'):budget(root,run,'112',{})
            with patch('controller.shutil.disk_usage',return_value=type('Disk',(),{'free':20*1024**3})()):
                result=budget(root,run,'112',{})
            self.assertEqual(result['fixed_reserve_bytes'],0)
            self.assertEqual(result['weight_and_masks_bytes'],WEIGHT_BYTES+MASK_BYTES)
            self.assertEqual(result['temporary_reserved_bytes'],2*1024**3)


if __name__=='__main__':unittest.main()
