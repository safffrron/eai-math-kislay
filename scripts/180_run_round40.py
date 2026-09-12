#!/usr/bin/env python3
"""Resumable research stages, whole-GPU workers, explicit failures and sparse progress."""
import argparse
import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from eaimath.frontier40 import *
from eaimath.frontier37 import POLICIES

CHILDREN=set()


def stop(signum,frame):
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid,signal.SIGTERM)
    raise KeyboardInterrupt('R40 stopped; completed stages and optimizer saves retained')


class Runner:
    def __init__(self,args):
        self.args=args
        self.gpus=args.gpus.split(',')
        if not all(g.isdigit() for g in self.gpus) or len(set(self.gpus))!=len(self.gpus):
            raise ValueError('Use unique physical GPU IDs: 2,3 or 1,2,3')
        self.path=Path('.work/r40/progress.json')
        self.state=json.loads(self.path.read_text()) if self.path.exists() else {'done':{},'started':time.time()}
        self.env=dict(os.environ)
        self.env.pop('CUDA_VISIBLE_DEVICES',None)
        self.env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',VLLM_ENABLE_V1_MULTIPROCESSING='0')
        self.tasks=['setup','data','restore_x_gdn','restore_b_prior']
        self.tasks += ['train_a_'+a for a in A_ARMS]+['train_b_'+a for a in B_ARMS]
        for arm in ('parent',*A_ARMS):
            self.tasks += ['restore_a_'+arm,'a_'+arm+'_gate','a_'+arm+'_dev']
        for arm in B_ARMS:
            self.tasks += ['physical_b_'+arm,'restore_b_'+arm]
        for arm in ('x_gdn','prior',*B_ARMS):
            self.tasks += ['b_'+arm+'_'+split for split in ('gate','dev','main')]
        self.tasks += ['nominate','restore_a_r39_short','restore_a_r39_answer']
        self.tasks += [f'a_{who}_audit_s{seed}' for who in ('reference','r39_short','r39_answer','nominee1','nominee2') for seed in (4010,4020)]
        self.tasks += [f'b_{who}_audit_s{seed}' for who in ('reference','prior','nominee1','nominee2') for seed in (4010,4020)]
        self.tasks += [f'b_{who}_qwen' for who in ('reference','prior','nominee1','nominee2')]
        self.tasks += ['collect','cleanup']

    def mark(self,key,value='done'):
        self.state['done'][key]=value
        atomic_json(self.path,self.state)
        print(f"[R40 PROGRESS] {len(self.state['done'])}/{len(self.tasks)} stages | elapsed {(time.time()-self.state['started'])/3600:.1f}h | {key}: {value}",flush=True)

    def launch(self,key,argv,gpu=None):
        directory=EVIDENCE/'logs'
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/(key+'.log')
        handle=path.open('a')
        handle.write(f'\nR40 {time.ctime()} physical GPU {gpu}: {list(map(str,argv))}\n')
        handle.flush()
        env=dict(self.env)
        if gpu is not None:
            env['CUDA_VISIBLE_DEVICES']=str(gpu)
        print(f'[R40] {key}: {path}'+(f' GPU {gpu}' if gpu is not None else ''),flush=True)
        child=subprocess.Popen(list(map(str,argv)),stdout=handle,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        child.log_path,child.log_handle=path,handle
        CHILDREN.add(child)
        return child

    def wait(self,active,mark=False):
        last=time.monotonic()
        failed=[]
        while active:
            for key,child in list(active.items()):
                if child.poll() is None:
                    continue
                child.log_handle.close()
                CHILDREN.discard(child)
                if child.returncode:
                    failed.append(key)
                    print(f'[R40 FAILED NOW] {key} exit={child.returncode}: {child.log_path}\n'+
                          '\n'.join(child.log_path.read_text(errors='replace').splitlines()[-30:]),flush=True)
                    print('Independent active workers may finish; no later stage will start.',flush=True)
                elif mark:
                    self.mark(key)
                del active[key]
            if active:
                time.sleep(2)
                if time.monotonic()-last>=1800:
                    print('[R40 heartbeat] active: '+', '.join(active)+'; failed: '+str(failed),flush=True)
                    last=time.monotonic()
        if failed:
            raise RuntimeError('Failed workers: '+', '.join(failed)+'; rerun same command to resume, no blind cleanup')

    def run(self,key,argv,gpu=None):
        if key not in self.state['done']:
            self.wait({key:self.launch(key,argv,gpu)},mark=True)

    def parallel(self,jobs):
        jobs=[j for j in jobs if j[0] not in self.state['done']]
        for i in range(0,len(jobs),len(self.gpus)):
            self.wait({key:self.launch(key,argv,gpu) for (key,argv),gpu in zip(jobs[i:i+len(self.gpus)],self.gpus)},mark=True)

    def restore(self,key,argv,out):
        if key in self.state['done']:
            return
        if out.exists():
            assert out.parent==ROOT/'restores' and not out.is_symlink()
            shutil.rmtree(out)  # Only this unfinished derived R40 restore.
        self.run(key,argv)

    def evaluate(self,key,model,keep,dataset,seed=4008,policy='ta'):
        if key in self.state['done']:
            return
        data=DATA/dataset
        wanted_rows=read_rows(data)
        count=min(len(self.gpus),len(wanted_rows))
        root=EVIDENCE/'shards'/key/f'n{count}'
        jobs={}
        for shard,gpu in enumerate(self.gpus[:count]):
            tag=key+(f'_shard{shard}of{count}' if count>1 else '')
            output=root/tag
            expected={r['example_id'] for r in wanted_rows[shard::count]}
            if (output/'summary.json').exists() and (output/'generations.jsonl').exists():
                rows=read_rows(output/'generations.jsonl')
                if len(rows)==len(expected) and {r['example_id'] for r in rows}==expected:
                    continue
            argv=[sys.executable,'scripts/02_baseline_eval.py','--model',model,'--examples-file',data,
                '--run-name',key,'--output-dir',root,'--backend','vllm','--max-new-tokens',32768,
                '--gpu-memory-utilization',.92,'--vllm-max-num-seqs',32,'--seed',seed,'--enable-thinking',
                '--vocab-keep-file',keep,'--num-shards',count,'--shard-index',shard,'--record-token-ids',
                '--stop-token-id',248044,'--stop-token-id',248046]
            for knob,value in POLICIES[policy].items():
                argv += ['--'+knob.replace('_','-'),value]
            jobs[tag]=self.launch(tag,argv,gpu)
        self.wait(jobs)
        self.wait({'merge':self.launch('merge_'+key,[sys.executable,'scripts/03_merge_shards.py','--prefix',key,'--experiments-dir',root])})
        rows=read_rows(root/key/'generations.jsonl')
        expected={r['example_id'] for r in wanted_rows}
        if len(rows)!=len(expected) or {r['example_id'] for r in rows}!=expected:
            raise RuntimeError('Incomplete evaluation '+key)
        write_rows(EVIDENCE/key/'generations.jsonl',rows)
        atomic_json(EVIDENCE/key/'summary.json',json.loads((root/key/'summary.json').read_text()))
        self.mark(key)

    def score(self,key):
        rows=read_rows(EVIDENCE/key/'generations.jsonl')
        return sum(bool(r['correct']) for r in rows)/len(rows)

    def execute(self):
        py=sys.executable
        self.run('setup',['bash','scripts/setup_round40.sh'])
        self.run('data',[py,'scripts/177_prepare_round40.py'])
        contract={'version':1,'data':sha(DATA/'manifest.json'),'a_parent':sha(A_PARENT),'x_gdn':sha(XGDN),
                  'a_steps':2048,'evaluation':'T1 thinking32768 neutral primary, Qwen secondary',
                  'references':{p:sha(p) for p in ('checkpoints/r39/artifacts/a_short_kd.pt',
                    'checkpoints/r39/artifacts/a_long_answer.pt','checkpoints/r39/adapters/full/adapter_model.safetensors',
                    'checkpoints/r39/adapters/full/adapter_config.json',str(XGDN)+'.keep_ids.json')}}
        cp=EVIDENCE/'contract.json'
        if cp.exists():
            if json.loads(cp.read_text())!=contract:raise RuntimeError('R40 frozen inputs changed')
        else:atomic_json(cp,contract)
        self.restore('restore_x_gdn',[py,'scripts/15_restore_submission.py','--model',SOURCE,'--artifact',XGDN,
            '--out',ROOT/'restores/x_gdn','--embedding-fill','token'],ROOT/'restores/x_gdn')
        self.restore('restore_b_prior',[py,'scripts/56_apply_adapter.py','--model',ROOT/'restores/x_gdn',
            '--adapter','checkpoints/r39/adapters/full','--keep-ids',str(XGDN)+'.keep_ids.json',
            '--out',ROOT/'restores/b_prior','--strict-fp32-merge'],ROOT/'restores/b_prior')
        self.parallel([('train_a_'+a,[py,'scripts/178_train_round40_a.py',a]) for a in A_ARMS])
        acquisition=json.loads((EVIDENCE/'acquisition.json').read_text())
        enabled=[a for a in B_ARMS if acquisition['arms'][a]['enabled']]
        for a in B_ARMS:
            if a not in enabled:
                for k in ['train_b_'+a,'physical_b_'+a,'restore_b_'+a,*('b_'+a+'_'+t for t in ('gate','dev','main'))]:
                    self.mark(k,'SKIPPED: fewer than8 hard training or2 validation IDs; explicitly untrained')
        self.parallel([('train_b_'+a,[py,'scripts/179_train_round40_b.py',a]) for a in enabled])
        a_models={}
        for arm in ('parent',*A_ARMS):
            artifact=A_PARENT if arm=='parent' else ROOT/'artifacts'/f'a_{arm}.pt'
            if artifact.stat().st_size>A_CEILING:
                for k in ('restore_a_'+arm,'a_'+arm+'_gate','a_'+arm+'_dev'):self.mark(k,'SIZE REJECTED')
                continue
            out=ROOT/'restores'/('a_'+arm);a_models[arm]=out
            self.restore('restore_a_'+arm,[py,'scripts/170_train_round39_a.py','restore','--artifact',artifact,'--out',out],out)
            for split in ('gate','dev'):self.evaluate('a_'+arm+'_'+split,out,out/'keep_ids.json',split+'.jsonl')
        for arm in enabled:
            self.run('physical_b_'+arm,[py,'scripts/55_validate_adapter_representation.py','--base-artifact',XGDN,
                '--keep-ids',str(XGDN)+'.keep_ids.json','--adapter',ROOT/'adapters'/arm,'--expected-rank',8,
                '--ceiling-bytes',B_CEILING,'--out',EVIDENCE/f'physical_b_{arm}.json'])
            out=ROOT/'restores'/('b_'+arm)
            self.restore('restore_b_'+arm,[py,'scripts/56_apply_adapter.py','--model',ROOT/'restores/x_gdn',
                '--adapter',ROOT/'adapters'/arm,'--keep-ids',str(XGDN)+'.keep_ids.json','--out',out,'--strict-fp32-merge'],out)
        for arm in ('x_gdn','prior',*enabled):
            out=ROOT/'restores'/('x_gdn' if arm=='x_gdn' else 'b_'+arm)
            for split in ('gate','dev','main'):self.evaluate('b_'+arm+'_'+split,out,str(XGDN)+'.keep_ids.json',split+'.jsonl')
        a_best=sorted([a for a in A_ARMS if a in a_models],key=lambda a:(self.score('a_'+a+'_gate')+self.score('a_'+a+'_dev'),self.score('a_'+a+'_dev')),reverse=True)[:2]
        b_best=sorted(enabled,key=lambda a:(self.score('b_'+a+'_dev'),self.score('b_'+a+'_main')),reverse=True)[:2]
        nomination={'a':a_best,'b':b_best,'rule':'A equal gate/dev sum then dev; B dev then main. Top2 each frozen before fresh audit. Exploratory selection, no automatic promotion.'}
        np=EVIDENCE/'nomination.json'
        if 'nominate' in self.state['done']:
            if json.loads(np.read_text())!=nomination:raise RuntimeError('Nomination changed')
        else:atomic_json(np,nomination);self.mark('nominate')
        audits_a={'reference':a_models['parent']}
        for tag,oldarm in (('r39_short','short_kd'),('r39_answer','long_answer')):
            out=ROOT/'restores'/('a_'+tag)
            self.restore('restore_a_'+tag,[py,'scripts/170_train_round39_a.py','restore','--artifact',
                f'checkpoints/r39/artifacts/a_{oldarm}.pt','--out',out],out)
            audits_a[tag]=out
        audits_b={'reference':ROOT/'restores/x_gdn','prior':ROOT/'restores/b_prior'}
        for band,choices,models in (('a',a_best,audits_a),('b',b_best,audits_b)):
            for i in (1,2):
                who=f'nominee{i}'
                if len(choices)<i:
                    for seed in (4010,4020):self.mark(f'{band}_{who}_audit_s{seed}','no eligible candidate')
                    if band=='b':self.mark(f'b_{who}_qwen','no eligible candidate')
                else:models[who]=ROOT/'restores'/f'{band}_{choices[i-1]}'
            for who,out in models.items():
                keep=out/'keep_ids.json' if band=='a' else str(XGDN)+'.keep_ids.json'
                for seed in (4010,4020):self.evaluate(f'{band}_{who}_audit_s{seed}',out,keep,'audit300.jsonl',seed)
                if band=='b':self.evaluate(f'b_{who}_qwen',out,keep,'main.jsonl',policy='qwen')
        self.run('collect',[py,'scripts/181_collect_round40.py'])
        if 'cleanup' not in self.state['done']:
            if not self.args.keep_restores:
                for path in (ROOT/'restores',ROOT/'learning'):
                    if path.exists():
                        if path.is_symlink():raise RuntimeError('Refuse cleanup through symlink')
                        shutil.rmtree(path)
                print('Removed completed R40 BF16 restores/optimizer intermediates only; packed models, adapters, data and raw evidence retained.')
            self.mark('cleanup','kept intermediates' if self.args.keep_restores else 'removed completed intermediates')
        print((EVIDENCE/'final-evidence.txt').read_text())
        print('ROUND 40 COMPLETE. No submission or automatic checkpoint.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('gpus')
    parser.add_argument('traces',nargs='?',default='data/traces.jsonl',help='Compatibility positional; new pinned DeepMath plus retained R38/39 pools')
    parser.add_argument('--keep-restores',action='store_true',help='Keep completed R40 restores and optimizer intermediates')
    args=parser.parse_args()
    lock=Path('.work/r40/runner.lock');lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('w') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
        Runner(args).execute()
