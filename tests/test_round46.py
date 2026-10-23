import json
import shutil
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from eaimath import frontier46 as f
from eaimath.frontier39 import script


def test_prefix_stops_before_final_answer_and_keeps_full_prompt():
    tok = SimpleNamespace(eos_token_id=999,unk_token_id=-1,
                          convert_tokens_to_ids=lambda t:998 if t=='</think>' else 999)
    wrong = dict(prompt_token_ids=[1]*10,generated_token_ids=list(range(10,210))+[998,999])
    ids = f.prefix_ids(wrong,tok,cap=128)
    assert len(ids)==128 and ids[:10]==wrong['prompt_token_ids'] and 998 not in ids
    assert f.prefix_ids(dict(prompt_token_ids=[1],generated_token_ids=[2]*20),tok) is None


def test_continuation_only_labels_never_teacher_or_wrong_tokens():
    job = dict(example_id='a',student_prefix=list(range(40)),prompt_length=8,
               teacher_ids=[999]*100)
    row = f.continuation_row(job,[41,42,43],2)
    ids,pos = f.target_sites(row)
    assert ids[:40]==job['student_prefix'] and ids[40:]==[41,42,43,2]
    assert min(pos)==39 and max(pos)==42
    assert 999 not in ids and all(int(i)+1>=row['loss_start'] for i in pos)
    ids2,pos2 = script('231_train_round45').ce_view(dict(ids=list(range(200)),prompt_length=8))
    ids3,pos3 = f.target_sites(dict(ids=list(range(200)),prompt_length=8))
    assert ids2==ids3 and torch.equal(pos2,pos3)


def test_repair_split_is_question_level_and_order_independent():
    rows=[dict(example_id=str(i)) for i in range(100)]
    train,val=f.split_accepted(rows)
    train2,val2=f.split_accepted(list(reversed(rows)))
    assert train==train2 and val==val2 and len(train)==80 and len(val)==20
    assert not {r['example_id'] for r in train}&{r['example_id'] for r in val}
    with pytest.raises(ValueError):f.split_accepted(rows+[rows[0]])


def test_verification_rejects_wrong_truncated_and_answer_only():
    m=script('236_generate_round46_repairs')
    good='Check the relevant conditions and compute the integer sum carefully. '+('reason '*20)+'</think>\n\\boxed{42}'
    assert m.assess(good,list(range(100)),'stop','42')['accepted']
    assert not m.assess(good,list(range(100)),'length','42')['accepted']
    assert not m.assess(good,list(range(100)),'stop','43')['accepted']
    assert not m.assess('</think>\\boxed{42}',list(range(100)),'stop','42')['accepted']


def test_mining_pairs_same_questions_and_separates_first_attempt_yield(tmp_path,monkeypatch):
    prep=script('235_prepare_round46')
    from transformers import AutoTokenizer
    tokenizer=SimpleNamespace(unk_token_id=-1,eos_token_id=999,
        convert_tokens_to_ids=lambda t:999,decode=lambda *a,**kw:'prefix')
    monkeypatch.setattr(AutoTokenizer,'from_pretrained',lambda *a,**kw:tokenizer)
    monkeypatch.setattr(f,'DATA',tmp_path/'data')
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    monkeypatch.setattr(f,'MIN_TRAIN',2)
    jobs,outputs=[],[]
    for i in range(10):
        for kind,attempt in [('blind',0),('witness',0),('witness',1)]:
            key=f'{i}:{kind}:{attempt}'
            jobs.append(dict(job_id=key,example_id=str(i),kind=kind,attempt=attempt,
                problem='question',answer='1',student_prefix=[1]*100,prompt_length=8,
                reference=dict(example_id=str(i),ids=[1]*20,prompt_length=8)))
            accepted=(i%2==0) if kind=='blind' else (i<4 or attempt==1)
            outputs.append(dict(job_id=key,accepted=accepted,text='verified continuation',
                                token_ids=[2]*(50 if attempt==0 else 40)))
    f.write_rows(f.DATA/'jobs_b.jsonl',jobs)
    f.write_rows(f.EVIDENCE/'repairs_b/generations.jsonl',outputs)
    prep.mine('b')
    report=json.loads((f.EVIDENCE/'mining_b.json').read_text())
    assert (report['blind_first_pass'],report['witness_first_pass'],report['witness_two_attempts'])==(5,4,10)
    assert (report['witness_only'],report['blind_only'],report['both'])==(2,3,2)
    assert report['status']=='READY' and report['train']==2 and report['heldout']==8
    rows=f.read_rows(f.DATA/'accepted_train_b.jsonl')+f.read_rows(f.DATA/'accepted_val_b.jsonl')
    assert all(r['reference']['example_id']==r['continuation']['example_id']==r['example_id'] for r in rows)
    assert all(r['job_id'].endswith(':1') and r['continuation']['loss_start']==100 for r in rows)


def test_reuse_requires_identity_policy_and_partition():
    r=dict(identity='a',seed=4510,n=3,shard_runtime=[dict(gpu_memory_utilization=.92,max_num_seqs=32,
        max_tokens=32000,dtype='bfloat16',vllm_version='0.19.1')])
    assert f.reusable_summary(r,'a',4510,3,.92,32)
    assert not f.reusable_summary(r,'b',4510,3,.92,32)
    assert not f.reusable_summary(r,'a',4510,3,.65,32)
    assert not f.reusable_summary({**r,'shard_runtime':r['shard_runtime']*2},'a',4510,3,.92,32)


def test_container_reuse_is_standalone_and_does_not_reencode_base(tmp_path,monkeypatch):
    from eaimath import week5_container as c
    original={'a':torch.arange(512,dtype=torch.int32),'b':torch.zeros(128),'copy':torch.zeros(128)}
    c.write_container(original,{'config.json':b'{}'},tmp_path/'parent',target=20,candidate='parent')
    encode=c.encode_bytes
    encoded=[]
    def observe(raw,width=1,effort='balanced'):
        encoded.append(raw)
        return encode(raw,width,effort)
    monkeypatch.setattr(c,'encode_bytes',observe)
    child={**original,'new':torch.ones(12)}
    receipt=c.write_container(child,{'config.json':b'{}'},tmp_path/'child',target=20,candidate='child',reuse_from=tmp_path/'parent')
    assert receipt['reused_encoded_streams']==4 and len(encoded)==1
    shutil.rmtree(tmp_path/'parent')
    restored,assets,_=c.read_container(tmp_path/'child')
    c.assert_exact(child,restored)
    assert assets=={'config.json':b'{}'}


def test_native_training_export():
    with script('145_smoke_round35').cpu_qwen35_kernels():
        script('240_smoke_round46').smoke()


@pytest.mark.parametrize('reject',[False,True])
def test_every_challenger_is_confirmed_and_resume_skips_work(tmp_path,monkeypatch,reject):
    run=script('238_run_round46')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(f,'ROOT',tmp_path/'weights')
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    runner=run.Runner(SimpleNamespace(gpus='2,3',keep_restores=True,gpu_memory_utilization=.92,max_num_seqs=32))
    def execute(key,cmd):
        if key in runner.state['done']:return
        if key.startswith('train_'):
            status='INSUFFICIENT_VERIFIED_REPAIRS' if reject and key!='train_c_ce256' else 'TRAINED'
            f.atomic_json(f.EVIDENCE/(key+'.json'),dict(status=status))
        if key=='collect':
            (f.EVIDENCE/'final-evidence.txt').write_text('complete')
        runner.mark(key)
    def parallel(jobs,mark=True,cpu=False):
        for key,cmd in jobs:execute(key,cmd)
    confirmed=[]
    def confirm(names):
        for name in names:
            keys=['dev_'+name]+[name+'_'+p for p,_,_ in f.PANELS]
            if not all(k in runner.state['done'] for k in keys):confirmed.append(name)
            for key in keys:
                if key not in runner.state['done']:runner.mark(key)
    monkeypatch.setattr(runner,'run',execute)
    monkeypatch.setattr(runner,'parallel',parallel)
    monkeypatch.setattr(runner,'confirm_many',confirm)
    runner.execute()
    assert len(runner.tasks)==len(set(runner.tasks))==68
    assert set(runner.state['done'])==set(runner.tasks)
    assert set(confirmed)==set(f.RETAINED)|({'c_ce256'} if reject else set(f.ARMS))
    monkeypatch.setattr(runner,'run',lambda *a,**kw:pytest.fail('Reran completed round'))
    runner.execute()


def test_evaluation_partition_survives_gpu_count_change(tmp_path,monkeypatch):
    run=script('238_run_round46')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(f,'DATA',tmp_path/'data')
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    runner=run.Runner(SimpleNamespace(gpus='3',keep_restores=False,gpu_memory_utilization=.65,max_num_seqs=8))
    wanted=[dict(example_id=str(i),problem='q',answer='1') for i in range(4)]
    f.write_rows(f.DATA/'dev.jsonl',wanted)
    monkeypatch.setattr(runner,'identity',lambda n:'hash')
    monkeypatch.setattr(runner,'fits',lambda n:True)
    launched=[]
    def parallel(jobs,mark=True,cpu=False):
        for key,cmd in jobs:
            assert cmd[1]==run.READY and cmd[2]=='b_r45_ce'
            assert cmd[cmd.index('--shards')+1]==1
            assert cmd[cmd.index('--gpu-memory-utilization')+1]==.65
            launched.append(key)
            dest=Path(cmd[cmd.index('--output')+1])
            f.write_rows(dest/'generations.jsonl',[dict(example_id=r['example_id'],problem='q',expected='1',
                prediction='1',text='1',correct=True,finished=True,tokens=1) for r in wanted])
            f.atomic_json(dest/'summary.json',dict(gpu_memory_utilization=.65,max_num_seqs=8))
    monkeypatch.setattr(runner,'parallel',parallel)
    runner.evaluate_batch([('dev_b_r45_ce','b_r45_ce','dev.jsonl',4510)])
    # Simulate completed raw outputs just before the coordinator wrote its receipt.
    runner.state['done'].pop('dev_b_r45_ce')
    runner.evaluate_batch([('dev_b_r45_ce','b_r45_ce','dev.jsonl',4510)])
    assert launched==['dev_b_r45_ce_shard0']


def test_r45_reuse_needs_no_restore(tmp_path,monkeypatch):
    run=script('238_run_round46')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(f,'DATA',tmp_path/'data')
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    monkeypatch.setattr(f,'PREVIOUS',tmp_path/'previous')
    runner=run.Runner(SimpleNamespace(gpus='2,3',keep_restores=False,gpu_memory_utilization=.92,max_num_seqs=32))
    wanted=[dict(example_id='x',problem='q',answer='1')]
    f.write_rows(f.DATA/'main.jsonl',wanted)
    old=f.PREVIOUS/'b_main'
    f.write_rows(old/'generations.jsonl',wanted)
    f.atomic_json(old/'summary.json',dict(n=1,seed=4510,identity='hash',shard_runtime=[dict(
        gpu_memory_utilization=.92,max_num_seqs=32,max_tokens=32000,dtype='bfloat16',vllm_version='0.19.1',
        source_sha256=f.sha(f.DATA/'main.jsonl'))]))
    monkeypatch.setattr(runner,'identity',lambda n:'hash')
    assert runner.reuse('b_main','b','main.jsonl',4510,wanted)
    assert f.generations_path('b_main')==old/'generations.jsonl'


def test_collector_keeps_both_contest_seeds_and_matched_repairs(tmp_path,monkeypatch):
    collect=script('239_collect_round46')
    paired_module=script('233_collect_round45')
    monkeypatch.setattr(collect,'script',lambda name:paired_module)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    f.atomic_json(Path('.work/r46/progress.json'),dict(done={'setup':'done'}))
    for name,correct in [('b',False),('b_matched_ce',False),('b_repair_ce',True)]:
        for suffix,_,_ in f.PANELS:
            key=name+'_'+suffix
            rows=[dict(example_id='q',problem='question',gold='1',predicted='1' if correct else '2',
                       response='trace',correct=correct,finished=True,num_generated_tokens=5)]
            f.write_rows(f.EVIDENCE/key/'generations.jsonl',rows)
            f.atomic_json(f.EVIDENCE/key/'summary.json',dict(n=1,accuracy=float(correct),trunc=0.,mean_tokens=5))
    collect.main()
    evidence=json.loads((f.EVIDENCE/'evidence.json').read_text())
    examples=json.loads((f.EVIDENCE/'failure-examples.json').read_text())
    for suffix,_,_ in f.PANELS:
        key='b_repair_vs_matched_'+suffix
        assert evidence['paired'][key]['net']==1
        assert examples['paired'][key]['win'][0]['example_id']=='q'
    assert evidence['paired']['b_repair_ce_contest_s4520']['net']==1
    assert examples['paired']['b_repair_ce_contest_s4520']['win'][0]['parent_prediction']=='2'


def test_ready_worker_restores_then_execs_without_serial_coordinator(monkeypatch):
    worker=script('241_round46_ready_worker')
    order=[]
    monkeypatch.setattr(worker,'script',lambda name:SimpleNamespace(restore=lambda n:order.append(('restore',n))))
    monkeypatch.setattr(worker.os,'execvp',lambda program,argv:order.append(('exec',program,argv)))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','3')
    worker.main(['b','--','python','gpu_task.py'])
    assert order==[('restore','b'),('exec','python',['python','gpu_task.py'])]


def test_ready_worker_does_not_start_gpu_command_after_restore_error(monkeypatch):
    worker=script('241_round46_ready_worker')
    def broken(name):raise ValueError('bad compressed stream')
    monkeypatch.setattr(worker,'script',lambda name:SimpleNamespace(restore=broken))
    monkeypatch.setattr(worker.os,'execvp',lambda *a:pytest.fail('Started invalid GPU model'))
    with pytest.raises(ValueError,match='bad compressed stream'):
        worker.main(['b','--','python','gpu_task.py'])


def test_restore_keeps_existing_cache_and_uses_parallel_decoder(tmp_path,monkeypatch):
    prep=script('235_prepare_round46')
    from eaimath import week5_restore
    monkeypatch.setattr(f,'ROOT',tmp_path/'weights')
    monkeypatch.setenv('R46_RESTORE_WORKERS','4')
    calls=[]
    def reconstruct(source,dest,**kw):
        calls.append(kw)
        dest.mkdir()
        (dest/'weights').write_bytes(b'complete')
        return dict(status='ready')
    monkeypatch.setattr(week5_restore,'reconstruct',reconstruct)
    prep.restore('b')
    prep.restore('b')
    assert calls==[dict(decode_workers=4)]
    assert (f.ROOT/'restores/b/weights').read_bytes()==b'complete'
