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
from eaimath.frontier39 import *
from eaimath.frontier37 import POLICIES

CHILDREN=set()


def stop(signum,frame):
    for child in list(CHILDREN):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid,signal.SIGTERM)
    raise KeyboardInterrupt('R39 stopped; completed stages and optimizer saves retained')


class Runner:
    def __init__(self,args):
        self.args=args
        self.gpus=args.gpus.split(',')
        if not all(g.isdigit() for g in self.gpus) or len(set(self.gpus))!=len(self.gpus):
            raise ValueError('Use unique physical GPU IDs: 2,3 or 1,2,3')
        self.path=Path('.work/r39/progress.json')
        self.state=json.loads(self.path.read_text()) if self.path.exists() else {'done':{},'started':time.time()}
        self.env=dict(os.environ)
        self.env.pop('CUDA_VISIBLE_DEVICES',None)
        self.env.update(PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',VLLM_ENABLE_V1_MULTIPROCESSING='0')
        self.tasks=['setup','audit','data','restore_x_gdn','restore_r34']
        self.tasks += ['train_a_'+a for a in A_ARMS]
        self.tasks += ['teacher_retries','assemble','train_b_full','train_b_repair']
        for a in B_ARMS:
            self.tasks += ['physical_b_'+a,'restore_b_'+a]
        for a in ('parent',*A_ARMS):
            self.tasks += ['restore_a_'+a,'a_'+a+'_gate','a_'+a+'_dev']
        for a in ('x_gdn',*B_ARMS):
            self.tasks += ['b_'+a+'_'+split for split in ('gate','dev','main')]
        self.tasks += ['nominate','r34_main_qwen','b_reference_qwen','b_nominee_qwen']
        for band in ('a','b'):
            for who in ('reference','nominee'):
                for seed in (3910,3920):
                    self.tasks += [f'{band}_{who}_audit_s{seed}']
        self.tasks += ['collect','cleanup']

    def mark(self,key,value='done'):
        self.state['done'][key]=value
        atomic_json(self.path,self.state)
        print(f"[R39 PROGRESS] {len(self.state['done'])}/{len(self.tasks)} stages | elapsed {(time.time()-self.state['started'])/3600:.1f}h | {key}: {value}",flush=True)

    def launch(self,key,argv,gpu=None):
        directory=EVIDENCE/'logs'
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/(key+'.log')
        handle=path.open('a')
        handle.write(f'\nR39 {time.ctime()} physical GPU {gpu}: {list(map(str,argv))}\n')
        handle.flush()
        env=dict(self.env)
        if gpu is not None:
            env['CUDA_VISIBLE_DEVICES']=str(gpu)
        print(f'[R39] {key}: {path}'+(f' GPU {gpu}' if gpu is not None else ''),flush=True)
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
                    print(f'[R39 FAILED NOW] {key} exit={child.returncode}: {child.log_path}\n'+
                          '\n'.join(child.log_path.read_text(errors='replace').splitlines()[-30:]),flush=True)
                    print('Independent active workers may finish; no later stage will start.',flush=True)
                elif mark:
                    self.mark(key)
                del active[key]
            if active:
                time.sleep(2)
                if time.monotonic()-last>=1800:
                    print('[R39 heartbeat] active: '+', '.join(active)+'; failed: '+str(failed),flush=True)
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
            shutil.rmtree(out)  # Only this unfinished derived R39 restore.
        self.run(key,argv)

    def evaluate(self,key,model,keep,dataset,seed=3908,policy='ta'):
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
        self.run('setup',['bash','scripts/setup_round39.sh'])
        self.run('audit',[py,'scripts/168_audit_round39.py'])
        self.run('data',[py,'scripts/169_prepare_round39.py'])
        contract={'version':1,'data':sha(DATA/'manifest.json'),'a_parent':sha(A_PARENT),'x_gdn':sha(XGDN),'r34':sha(R34),
                  'a_steps':1024,'evaluation':'T1 thinking 32768; neutral primary; Qwen secondary'}
        cp=EVIDENCE/'contract.json'
        if cp.exists():
            assert json.loads(cp.read_text())==contract,'R39 inputs changed; do not mix experiments'
        else:
            atomic_json(cp,contract)
        for name,artifact in (('x_gdn',XGDN),('r34',R34)):
            out=ROOT/'restores'/name
            self.restore('restore_'+name,[py,'scripts/15_restore_submission.py','--model',SOURCE,'--artifact',artifact,
                '--out',out,'--embedding-fill','token'],out)
        self.parallel([('train_a_'+a,[py,'scripts/170_train_round39_a.py',a]) for a in A_ARMS])
        if 'teacher_retries' not in self.state['done']:
            self.wait({f'retries{i}':self.launch(f'retries{i}',[py,'scripts/171_repairs_round39.py','generate',
                '--shard',i,'--shards',len(self.gpus)],gpu) for i,gpu in enumerate(self.gpus)})
            self.mark('teacher_retries')
        self.run('assemble',[py,'scripts/171_repairs_round39.py','assemble'])
        yield_report=json.loads((EVIDENCE/'repair-yield.json').read_text())
        enabled=['full','repair'] if yield_report['repair_contrast_enabled'] else ['full']
        if 'repair' not in enabled:
            self.mark('train_b_repair','<32 distinct matched repairs; contrast not trained')
        self.parallel([('train_b_'+a,[py,'scripts/172_train_round39_b.py',a]) for a in enabled])
        for arm in B_ARMS:
            if arm not in enabled:
                for key in ('physical_b_'+arm,'restore_b_'+arm,*('b_'+arm+'_'+s for s in ('gate','dev','main'))):
                    self.mark(key,'not trained')
                continue
            self.run('physical_b_'+arm,[py,'scripts/55_validate_adapter_representation.py','--base-artifact',XGDN,
                '--keep-ids',str(XGDN)+'.keep_ids.json','--adapter',ROOT/'adapters'/arm,'--expected-rank',8,
                '--ceiling-bytes',B_CEILING,'--out',EVIDENCE/f'physical_b_{arm}.json'])
            out=ROOT/'restores'/('b_'+arm)
            self.restore('restore_b_'+arm,[py,'scripts/56_apply_adapter.py','--model',ROOT/'restores/x_gdn',
                '--adapter',ROOT/'adapters'/arm,'--keep-ids',str(XGDN)+'.keep_ids.json','--out',out,'--strict-fp32-merge'],out)
        eligible_a=[]
        for arm in ('parent',*A_ARMS):
            artifact=A_PARENT if arm=='parent' else ROOT/'artifacts'/f'a_{arm}.pt'
            out=ROOT/'restores'/('a_'+arm)
            if artifact.stat().st_size>A_CEILING:
                for key in ('restore_a_'+arm,'a_'+arm+'_gate','a_'+arm+'_dev'):
                    self.mark(key,'physical A size rejected')
                continue
            eligible_a.append(arm)
            self.restore('restore_a_'+arm,[py,'scripts/170_train_round39_a.py','restore','--artifact',artifact,'--out',out],out)
            for split in ('gate','dev'):
                self.evaluate('a_'+arm+'_'+split,out,out/'keep_ids.json',split+'.jsonl')
        for arm in ('x_gdn',*enabled):
            out=ROOT/'restores'/('x_gdn' if arm=='x_gdn' else 'b_'+arm)
            for split in ('gate','dev','main'):
                self.evaluate('b_'+arm+'_'+split,out,str(XGDN)+'.keep_ids.json',split+'.jsonl')
        nominees_a=[a for a in eligible_a if a!='parent']
        a_best=max(nominees_a,key=lambda a:(self.score('a_'+a+'_gate'),self.score('a_'+a+'_dev'))) if nominees_a else 'parent'
        b_best=max(enabled,key=lambda a:(self.score('b_'+a+'_dev'),self.score('b_'+a+'_main')))
        nomination={'a':a_best,'b':b_best,'rule':'A gate then dev; B dev then main; frozen before audit. Audit strongest challenger even if not an improvement; no automatic promotion.',
                    'repair_pairs':yield_report['matched_pairs']}
        np=EVIDENCE/'nomination.json'
        if 'nominate' in self.state['done']:
            assert json.loads(np.read_text())==nomination
        else:
            atomic_json(np,nomination)
            self.mark('nominate')
        self.evaluate('r34_main_qwen',ROOT/'restores/r34',str(R34)+'.keep_ids.json','main.jsonl',policy='qwen')
        self.evaluate('b_reference_qwen',ROOT/'restores/x_gdn',str(XGDN)+'.keep_ids.json','main.jsonl',policy='qwen')
        self.evaluate('b_nominee_qwen',ROOT/'restores'/('b_'+b_best),str(XGDN)+'.keep_ids.json','main.jsonl',policy='qwen')
        for band,models in (('a',('a_parent','a_'+a_best)),('b',('x_gdn','b_'+b_best))):
            for who,name in zip(('reference','nominee'),models):
                out=ROOT/'restores'/name
                keep=out/'keep_ids.json' if band=='a' else str(XGDN)+'.keep_ids.json'
                for seed in (3910,3920):
                    self.evaluate(f'{band}_{who}_audit_s{seed}',out,keep,'audit300.jsonl',seed)
        self.run('collect',[py,'scripts/174_collect_round39.py'])
        if 'cleanup' not in self.state['done']:
            path=ROOT/'restores'
            if not self.args.keep_restores and path.exists():
                assert not path.is_symlink()
                shutil.rmtree(path)
                print('Removed only completed R39 BF16 restores; retained packed artifacts, adapters, training state and raw evidence.',flush=True)
            self.mark('cleanup','retained restores' if self.args.keep_restores else 'removed reproducible R39 restores')
        print((EVIDENCE/'final-evidence.txt').read_text())
        print('ROUND 39 COMPLETE. No submission, no automatic frontier claim or narrative checkpoint.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('gpus')
    parser.add_argument('traces',nargs='?',default='data/traces.jsonl',help='Compatibility positional; uses frozen R38 training populations, not new traces')
    parser.add_argument('--keep-restores',action='store_true')
    args=parser.parse_args()
    lock=Path('.work/r39/runner.lock')
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('w') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGINT,stop)
        signal.signal(signal.SIGTERM,stop)
        Runner(args).execute()
