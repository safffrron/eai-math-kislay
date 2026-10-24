import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
import torch
from eaimath import frontier47 as f
from eaimath.frontier39 import script


@pytest.mark.parametrize('value,expected',[
    ('1,234',1234),('0.5',Fraction(1,2)),('\\frac{-1}{-2}',Fraction(1,2)),
    ('-\\frac{1}{2}',Fraction(-1,2)),('1.5/2',Fraction(3,4)),('0',0),
    ('(1,2)',None),('3<lambda<=4',None),('x=3',None),('Q',None),('1/0',None),
    ('5%',None),('42 dollars',None),('1,23',None),('1e999999',None)])
def test_numeric_scope(value,expected):assert f.number(value)==expected


def test_reward_uses_only_single_final_numeric_answer():
    assert f.reward('wrong \\boxed{2}</think>\n\\boxed{1/2}','0.5')==1
    assert f.reward('\\boxed{2} \\boxed{3}','3')==0
    assert f.reward('\\boxed{3} or 4','3')==0
    assert f.reward('\\boxed{Q}','Q')==0
    assert f.reward('\\boxed{0.3333}','1/3')==0


def test_rloo_zero_for_uniform_rewards_and_policy_gradients_have_right_sign():
    assert f.advantages([1]*4)==[0]*4
    assert f.advantages([0]*4)==[0]*4
    adv=f.advantages([1,0,0,0]);assert adv==[1,-1/3,-1/3,-1/3]
    good=torch.tensor([-2.],requires_grad=True);old=torch.tensor([-2.])
    loss,_=f.policy_loss(good,old,old,1,beta=0);loss.backward();assert good.grad<0
    bad=torch.tensor([-2.],requires_grad=True)
    loss,_=f.policy_loss(bad,old,old,-1,beta=0);loss.backward();assert bad.grad>0
    clipped=torch.tensor([0.],requires_grad=True)
    loss,stats=f.policy_loss(clipped,old,old,1,beta=0);loss.backward()
    assert clipped.grad==0 and stats['clip_fraction']==1


def test_full_completion_sites_change_and_never_label_prompt_or_truncate():
    row=dict(ids=list(range(800)),prompt_length=100)
    a=f.sites(row,1,128);b=f.sites(row,2,128)
    assert len(a)==128 and not torch.equal(a,b) and min(a)>=99 and max(a)<=798
    assert min(a)<150 and max(a)>700
    with pytest.raises(ValueError):f.sites(dict(ids=[1]*20000,prompt_length=100),1)


def test_mining_excludes_incomplete_uniform_and_duplicates_not_rewarding_shortness():
    def group(key,rewards,finished=True,source='math'):
        return dict(example_id=key,source=source,samples=[dict(reward=r,finished=finished) for r in rewards])
    rows=[group('a',[1,1,1,1]),group('b',[0,0,0,0]),group('c',[0,1,0,1]),
          group('d',[0,1,0,1],False),group('e',[0,0,0,1],source='gsm')]
    selected,report=f.selected_groups(rows)
    assert {r['example_id'] for r in selected}=={'c','e'}
    assert report==dict(total=5,complete=4,mixed=2,selected=2,all_correct=1,all_wrong=1,incomplete=1)


def test_data_sources_are_numeric_train_not_arbitrary_constructive_gold():
    prep=script('242_prepare_round47')
    row=prep.source_row(dict(question='How many apples?',answer='Add <<2+2=4>>4.\n#### 4'),'gsm','x')
    assert row['answer']=='4' and row['source_split']=='train' and '<<' not in row['solution']
    assert prep.source_row(dict(problem='Construct a sequence.',solution='\\boxed{1}'),'math','x') is None
    assert prep.source_row(dict(problem='Find the sum.',solution='\\boxed{1/2}'),'math','x')['answer']=='1/2'
    assert prep.source_row(dict(problem='Find the matrix.',solution='\\boxed{-I}'),'math','x') is None


def test_native_two_wave_training_and_export():
    with script('145_smoke_round35').cpu_qwen35_kernels():script('248_smoke_round47').smoke()


def test_train_only_data_freezes_disjoint_pools_and_final_holdout(tmp_path,monkeypatch):
    prep=script('242_prepare_round47')
    for key,val in dict(DATA=tmp_path/'data',PREVIOUS_DATA=tmp_path/'old',POOL=4).items():monkeypatch.setattr(f,key,val)
    for panel in ('dev','main','gsm','contest'):
        f.write_rows(f.PREVIOUS_DATA/(panel+'.jsonl'),[dict(example_id='eval',problem='Compute algebra 0',answer='0')])
    from transformers import AutoTokenizer
    monkeypatch.setattr(AutoTokenizer,'from_pretrained',lambda *a,**kw:object())
    monkeypatch.setattr(prep,'tokenize',lambda row,tok:{**row,'ids':[1,2,3],'prompt_length':1,'prompt_ids':[1]})
    calls=[]
    def load(repo,config,split,revision):
        calls.append((repo,config,split,revision))
        if 'gsm' in repo:
            return [dict(question=f'GSM compute {i}',answer=f'Reason.\n#### {i}') for i in range(170)]
        return [dict(problem=f'Compute {config} {i}',solution='Reason.\\boxed{'+str(i)+'}') for i in range(25)]
    monkeypatch.setitem(sys.modules,'datasets',SimpleNamespace(load_dataset=load))
    monkeypatch.setitem(sys.modules,'huggingface_hub',SimpleNamespace(HfApi=lambda:SimpleNamespace(dataset_info=lambda r:SimpleNamespace(sha='pin123'))))
    prep.data()
    assert len(calls)==8 and all(c[2:] == ('train','pin123') for c in calls)
    fresh=f.read_rows(f.DATA/'fresh.jsonl');assert len(fresh)==256
    assert all('ids' not in r and 'solution' not in r for r in fresh)
    pools=[f.read_rows(f.DATA/f'pool{w}.jsonl') for w in (1,2,3)]
    ids=[r['example_id'] for r in fresh+sum(pools,[])]
    assert len(ids)==len(set(ids))==268
    assert all(len(rows)==4 and sum(r['source']=='math' for r in rows)==2 for rows in pools)
    assert all(r['problem']!='Compute algebra 0' for r in fresh+sum(pools,[]))
    prep.data();assert len(calls)==8
    (f.DATA/'pool1.jsonl').write_text('{}\n')
    with pytest.raises(ValueError,match='Frozen R47 data changed'):prep.data()


def test_complete_schedule_and_resume(tmp_path,monkeypatch):
    run=script('245_run_round47');monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(f,'ROOT',tmp_path/'weights');monkeypatch.setattr(f,'EVIDENCE',tmp_path/'runtime')
    runner=run.Runner(SimpleNamespace(gpus='2,3',gpu_memory_utilization=.92,max_num_seqs=32,keep_restores=True))
    called=[]
    def parallel(jobs,cpu=False):
        for key,cmd in jobs:
            if key in runner.state['done']:continue
            called.append(key)
            if key=='collect':
                f.EVIDENCE.mkdir(exist_ok=True);(f.EVIDENCE/'final-evidence.txt').write_text('complete')
            runner.mark(key)
    def evaluate(names,dev=False):
        for n in names:
            keys=['dev_'+n] if dev else [n+'_'+p for p,_,_ in f.PANELS]
            for k in keys:
                if k not in runner.state['done']:runner.mark(k)
    monkeypatch.setattr(runner,'parallel',parallel);monkeypatch.setattr(runner,'evaluate',evaluate)
    runner.execute()
    assert len(runner.tasks)==len(set(runner.tasks))==91
    assert set(runner.state['done'])==set(runner.tasks)
    assert called.index('rollout_b_w2')>called.index('package_b_rl_w1')
    assert called.index('train_b_rl_w3')>called.index('rollout_b_w3')
    count=len(called);runner.execute();assert len(called)==count


def test_exact_parent_alias_reuse_needs_no_model_restore(tmp_path,monkeypatch):
    run=script('245_run_round47');monkeypatch.chdir(tmp_path)
    for key,val in dict(DATA=tmp_path/'data',EVIDENCE=tmp_path/'new',PREVIOUS=tmp_path/'old',RETAINED={'c':tmp_path/'model'}).items():monkeypatch.setattr(f,key,val)
    f.RETAINED['c'].write_bytes(b'weights');wanted=[dict(example_id='q',problem='p',answer='1')]
    f.write_rows(f.DATA/'main.jsonl',wanted)
    f.write_rows(f.PREVIOUS/'c_short6_main/generations.jsonl',wanted)
    f.atomic_json(f.PREVIOUS/'c_short6_main/summary.json',dict(n=1,identity=f.sha(f.RETAINED['c']),seed=4510,
        shard_runtime=[dict(source_sha256=f.sha(f.DATA/'main.jsonl'),gpu_memory_utilization=.92,
          max_num_seqs=32,max_tokens=32000,dtype='bfloat16',vllm_version='0.19.1')]))
    runner=run.Runner(SimpleNamespace(gpus='3',gpu_memory_utilization=.92,max_num_seqs=32,keep_restores=False))
    assert runner.reuse('c','main','main.jsonl',4510)
    assert not runner.reuse('c','fresh','main.jsonl',4710)


def test_changed_source_evaluation_is_not_reused(tmp_path,monkeypatch):
    run=script('247_eval_round47');model=tmp_path/'model';dest=tmp_path/'output';data=tmp_path/'data.jsonl'
    f.atomic_json(model/'r47-restore.json',dict(sha256='new'))
    f.write_rows(data,[dict(example_id='q')])
    f.atomic_json(dest/'r47-contract.json',dict(model=str(model),package_sha='old',data=f.sha(data),seed=4510))
    monkeypatch.setattr(sys,'argv',['eval','--model',str(model),'--output',str(dest),'--examples',str(data),'--seed','4510'])
    with pytest.raises(ValueError,match='identity changed'):run.main()


def test_rollout_batches_resume_and_exact_token_logps(tmp_path,monkeypatch):
    rollout=script('243_rollout_round47');prep=script('242_prepare_round47')
    for key,val in dict(DATA=tmp_path/'data',EVIDENCE=tmp_path/'evidence',ROOT=tmp_path/'weights',
        RETAINED={'b':tmp_path/'parent'},MIN_GROUPS=1).items():monkeypatch.setattr(f,key,val)
    f.RETAINED['b'].write_bytes(b'model')
    pool=[dict(example_id='q',source='math',problem='1+1?',answer='2',prompt_ids=[1,2],ids=[1,2,3,4],prompt_length=2)]
    f.write_rows(f.DATA/'pool1.jsonl',pool)
    calls=[]
    class LLM:
        def __init__(self,**kw):calls.append(kw)
        def generate(self,prompts,params):
            assert params[0]['n']==4 and params[0]['top_p']==1 and params[0]['presence_penalty']==0
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[3,4],logprobs=[{3:SimpleNamespace(logprob=-1.)},{4:SimpleNamespace(logprob=-2.)}],
                text='</think>\\boxed{'+str(2 if i%2 else 3)+'}',finish_reason='stop') for i in range(4)])]
    monkeypatch.setitem(sys.modules,'vllm',SimpleNamespace(LLM=LLM,SamplingParams=lambda **kw:kw))
    monkeypatch.setattr(prep,'restore',lambda n:None)
    # Dynamic script loader receives our light restore shim.
    import eaimath.frontier39 as common
    monkeypatch.setattr(common,'script',lambda n:prep)
    rollout.generate('b',1,.65,8);rollout.generate('b',1,.6,4)
    assert len(calls)==1
    selected=f.read_rows(f.DATA/'selected_b_w1.jsonl')
    assert selected[0]['samples'][0]['old_logps']==[-1.,-2.]
    assert selected[0]['samples'][0]['positions']==[1,2]
    assert json.loads((f.EVIDENCE/'mining_b_w1.json').read_text())['selected']==1


def test_collection_keeps_raw_scores_paired_flips_and_failures(tmp_path,monkeypatch):
    collect=script('246_collect_round47');monkeypatch.setattr(f,'EVIDENCE',tmp_path/'evidence')
    monkeypatch.setattr(f,'DATA',tmp_path/'data')
    for name,correct in [('b',False),('b_ce_w3',False),('b_rl_w3',True)]:
        row=dict(example_id='x',problem='2+2',gold='4',predicted='4' if correct else '3',
                 response='my solution',correct=correct,finished=True,num_generated_tokens=10)
        f.write_rows(f.EVIDENCE/(name+'_main')/'generations.jsonl',[row])
        f.atomic_json(f.EVIDENCE/(name+'_main')/'summary.json',dict(n=1,accuracy=float(correct),trunc=0.,mean_tokens=10))
    collect.main()
    evidence=json.loads((f.EVIDENCE/'evidence.json').read_text())
    failures=json.loads((f.EVIDENCE/'failure-examples.json').read_text())
    assert evidence['paired']['b_rl_w3_main']['net']==1
    assert evidence['paired']['b_rl_vs_ce_main']['net']==1
    assert failures['paired']['b_rl_w3_main']['win'][0]['parent_prediction']=='3'
    assert failures['failures']['b_main']['finished_wrong'][0]['response_tail']=='my solution'
