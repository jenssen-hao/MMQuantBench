import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import patch, Mock

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"model-eval"),str(ROOT/"methods/MQuant")]
from lmms_eval.judges import activitynetqa as judge
from calibration import select_indices
import torch
from torch import nn
from vision_quant import smoothquant, noisyquant
from vision_quant.gptq.qwen3vl import ActivationQuantLinear


class MethodIsolationTests(unittest.TestCase):
    def test_runners_select_each_methods_qmllm_in_separate_processes(self):
        def load_script(name):
            spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        evaluation=load_script('run_benchmark')
        preparation=load_script('prepare_quantization')
        probe='''import importlib,importlib.util,json,qmllm,sys
modules=['qmllm.quantization.quant_funcs','qmllm.quantization.qlinear']
paths={name:importlib.import_module(name).__file__ for name in modules}
paths['entry']=importlib.util.find_spec('qmllm.methods.'+sys.argv[1]+'.entry').origin
print(json.dumps({'package_paths':list(qmllm.__path__),'modules':paths}))'''
        for method,other in [('mbq','QIG'),('qig','MBQ')]:
            backend=ROOT/'methods'/method.upper()
            with patch.dict(os.environ,{'PYTHONPATH':str(ROOT/'methods'/other),
                                        'PYTHONDONTWRITEBYTECODE':'1'}):
                for joint in (False,True):
                    argv=['run_benchmark','--method',method,'--model','qwen3_vl',
                          '--model-path','/tmp/tiny-model','--scale-path','/tmp/scales.pt',
                          '--dry-run']
                    if joint:
                        argv+=['--vit-method','gptq','--w-bits','4','--visual-w-bits','4',
                               '--visual-a-bits','8','--vit-calibration-tsv','/tmp/calibration.tsv']
                    with patch.object(sys,'argv',argv):
                        args=evaluation.parse_args()
                    _,cwd,env=evaluation.build_command(args)
                    result=json.loads(subprocess.check_output(
                        [sys.executable,'-c',probe,method],cwd=cwd,env=env,text=True).splitlines()[-1])
                    self.assertEqual([Path(p).resolve() for p in result['package_paths']],
                                     [(backend/'qmllm').resolve()])
                    for path in result['modules'].values():
                        self.assertTrue(Path(path).resolve().is_relative_to(backend.resolve()),path)
                env=preparation.common_environment(args,backend)
                result=json.loads(subprocess.check_output(
                    [sys.executable,'-c',probe,method],cwd=backend,env=env,text=True).splitlines()[-1])
                for path in result['modules'].values():
                    self.assertTrue(Path(path).resolve().is_relative_to(backend.resolve()),path)


class JudgeTests(unittest.TestCase):
    def test_cache_identity_includes_model_prompt_and_prediction(self):
        response=Mock()
        response.json.return_value={"model":judge.DEFAULT_MODEL,"choices":[{"message":{"content":"{'pred': 'yes', 'score': 5}"}}]}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,{"OPENAI_API_KEY":"test"}), patch("requests.post",return_value=response) as post:
            judge.get_eval("q","a","p",cache_dir=directory)
            judge.get_eval("q","a","p",cache_dir=directory)
            self.assertEqual(post.call_count,1)
            judge.get_eval("q","a","changed",cache_dir=directory)
            judge.get_eval("q","a","p",model="different-model",cache_dir=directory)
            self.assertEqual(post.call_count,3)
            self.assertEqual(len(list(Path(directory).glob("*.json"))),3)

    def test_api_failure_keeps_prediction_and_does_not_score_zero(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,{"OPENAI_API_KEY":"test"}), patch("requests.post",side_effect=__import__("requests").exceptions.ConnectionError("offline")):
            with self.assertRaises(RuntimeError):
                judge.get_eval("question","answer","prediction",cache_dir=directory,retries=1)
            paths=list(Path(directory).glob("*.pending.json"))
            self.assertEqual(len(paths),1)
            self.assertEqual(json.loads(paths[0].read_text())["pred"],"prediction")
        spec=importlib.util.spec_from_file_location("activitynetqa_task",ROOT/"model-eval/lmms_eval/tasks/activitynetqa/utils.py")
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with patch.object(module,"get_eval",side_effect=RuntimeError("offline")):
            with self.assertRaises(RuntimeError):
                module.activitynetqa_process_results({"question":"q","answer":"a"},["p"])

    def test_malformed_judge_output_is_retried_and_retained(self):
        response=Mock();response.json.return_value={"choices":[{"message":{"content":"not a score"}}]}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,{"OPENAI_API_KEY":"test"}), patch("requests.post",return_value=response) as post, patch.object(judge.time,"sleep"):
            with self.assertRaises(RuntimeError):judge.get_eval("q","a","p",cache_dir=directory,retries=2)
            self.assertEqual(post.call_count,2)
            self.assertTrue(list(Path(directory).glob("*.pending.json")))
        for content in ("{'pred':'maybe','score':5}","{'pred':'yes','score':6}","{'pred':'no','score':True}"):
            with self.assertRaises(ValueError):judge.parse_score(content)


class SelectionTests(unittest.TestCase):
    def test_published_ids_match_live_selectors(self):
        with (ROOT/"paper_results/track3/track3_calibration_sample_manifest.csv").open() as handle:
            rows=list(csv.DictReader(handle))
        for rule,count,mode in [("mquant_gptq_first128",128,"first_n"),("mquant_static_floor_linspace256",256,"floor_linspace"),("vit_gptq_smoothquant_noisyquant_linspace128",128,"floor_linspace")]:
            actual=select_indices(5000,count,mode)
            published=[int(row["row_position"]) for row in rows if row["selection_rule"]==rule]
            self.assertEqual(actual,published)
            self.assertEqual(len(set(actual)),count)
        self.assertEqual(select_indices(5,1),[0])
        with self.assertRaises(ValueError):select_indices(5,6)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=nn.LayerNorm(8);self.norm2=nn.LayerNorm(8)
        self.attn=nn.Module();self.attn.qkv=nn.Linear(8,8);self.attn.proj=nn.Linear(8,8)
        self.mlp=nn.Module();self.mlp.linear_fc1=nn.Linear(8,16);self.mlp.linear_fc2=nn.Linear(16,8)
    def forward(self,x):
        x=x+self.attn.proj(self.attn.qkv(self.norm1(x)))
        return x+self.mlp.linear_fc2(torch.relu(self.mlp.linear_fc1(self.norm2(x))))


class Vision(nn.Module):
    def __init__(self):
        super().__init__();self.patch_embed=nn.Linear(8,8);self.blocks=nn.ModuleList([Block(),Block()]);self.merger=nn.Linear(8,8)
    def forward(self,x):
        x=self.patch_embed(x)
        for block in self.blocks:x=block(x)
        return self.merger(x)


class VisionTests(unittest.TestCase):
    def test_generic_adapters_preserve_patch_and_merger(self):
        torch.manual_seed(42)
        x=torch.randn(5,8)
        for method in ("smoothquant","noisyquant"):
            vision=Vision().eval();before=copy.deepcopy(vision.state_dict())
            runs=[lambda:vision(x),lambda:vision(x*.5)]
            if method=="smoothquant":
                artifact=smoothquant.collect_qwen3vl_vision_scales(vision,runs,2)
                summary=smoothquant.apply_qwen3vl_vision_smoothquant(vision,artifact,4,8)
            else:
                artifact=noisyquant.collect_qwen3vl_vision_noisyquant(vision,runs,2,clip_search_steps=2,mean_search_steps=2,noise_search_steps=2)
                summary=noisyquant.apply_qwen3vl_vision_noisyquant(vision,artifact,4,8)
            self.assertEqual(artifact["num_samples"],2)
            self.assertEqual(summary.num_quantized_linears,8)
            for key in ("patch_embed.weight","patch_embed.bias","merger.weight","merger.bias"):
                self.assertTrue(torch.equal(vision.state_dict()[key],before[key]))
            self.assertTrue(torch.isfinite(vision(x)).all())
            self.assertEqual(len(vision._forward_hooks),0)

    def test_incomplete_vision_calibration_is_rejected_and_hooks_removed(self):
        vision=Vision().eval();x=torch.randn(3,8)
        with self.assertRaises(RuntimeError):
            smoothquant.collect_qwen3vl_vision_scales(vision,[lambda:vision(x)],2)
        self.assertEqual(len(vision._forward_hooks),0)
        self.assertTrue(torch.isfinite(vision(x)).all())

    def test_gptq_a8_wrapper_is_finite(self):
        layer=nn.Linear(8,4);wrapped=ActivationQuantLinear(layer,8)
        x=torch.randn(3,8)
        self.assertTrue(torch.isfinite(wrapped(x)).all())
        self.assertLess((layer(x)-wrapped(x)).abs().max().item(),.05)

if __name__=="__main__":unittest.main()
