"""Portable reproduction of the protect-down mixed-bit submission.

Train-only input corpora are explicit. All numerical decoder inputs are in
model.safetensors; decompression never imports or runs this pipeline.
"""
import gc
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).parent


def load_script(name):
    spec=importlib.util.spec_from_file_location(name,HERE/'training'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def invoke(name,argv):
    module=load_script(name)
    previous=sys.argv
    try:
        sys.argv=[module.__file__,*map(str,argv)]
        module.main()
    finally:sys.argv=previous
    gc.collect()
    import torch
    if torch.cuda.is_available():torch.cuda.empty_cache()


def deployment(payload):
    return {k:payload[k] for k in ('format','state_dict','aliases','keep_ids',
            'embedding_predictor','input_embedding_extension') if k in payload}


def build_gptq(source,work,traces,config,source_config,vocab):
    pre=work/(config+'-source'); quant=work/(config+'-gptq'); packed=work/(config+'.ptz')
    invoke('07_make_checkpoint',['--model',source,'--config',source_config,'--group-size',128,
                                '--quant-device','cuda:0','--out',pre])
    invoke('10_build_gptq',['--model',pre,'--calibration',traces,'--config',config,
        '--gptq-components','mlp','linear_attn','--num-samples',128,'--max-calibration-tokens',4096,
        '--group-size',128,'--activation-order','gar','--seed',0,'--device','cuda:0','--out',quant])
    invoke('14_pack_submission',['--gptq-model',quant,'--vocab-corpus',traces,'--vocab-size',vocab,
        '--vocab-strategy','problem-first','--group-size',128,'--embedding-predictor','token272',
        '--predictor-device','cuda:0','--lossless-codec','zlib','--zlib-level',6,
        '--ceiling-bytes',10_000_000_000,'--out',packed])
    # The 10GB limit above permits intermediate models, NOT final eligibility.
    return packed


def run(args):
    sys.path.insert(0,str(HERE/'vendor'))
    import torch
    from eaimath.artifact import load_artifact
    from eaimath.week5_budget import hybrid
    from eaimath.week5_container import write_container, file_sha
    from compression.assets import runtime_assets
    torch.set_num_threads(8)
    source=args.checkpoint_path.resolve();out=args.output_path.resolve()
    if not (source/'config.json').is_file():raise ValueError('Supply a local BF16 HF directory')
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    frozen=json.loads((HERE/'selection.json').read_text())
    if args.autoround_artifact:
        high=load_artifact(args.autoround_artifact);low=load_artifact(args.gptq_artifact)
        if high.get('source',{}).get('r35_arm')!='ar_200':raise ValueError('Expected fitted AutoRound200 source')
        if file_sha(args.gptq_artifact)!=frozen['gptq_source_sha256']:
            raise ValueError('Packaging-only mode requires the recorded MLP3 source')
    else:
        data=args.calibration_dir.resolve()
        traces=data/'traces.jsonl'; gold=data/'r35/gold.jsonl'
        for path in (traces,gold):
            if not path.is_file():raise FileNotFoundError(f'Supply the documented train-only calibration file: {path}')
        work=(args.work_dir or out.with_name(out.name+'-training')).resolve()
        if work.exists() and any(work.iterdir()):raise FileExistsError('Use a new empty training work_dir')
        work.mkdir(parents=True,exist_ok=True)
        if not args.prepared_source:
            short=work/'short2500'
            invoke('09_brevity_sft',['--model',source,'--traces',traces,'--out',short,'--epochs',1,
                '--batch-size',1,'--grad-accum',16,'--lr',5e-5,'--lora-rank',16,'--lora-alpha',32,
                '--max-length',4096,'--max-trace-tokens',2500,'--seed',6013,'--device','cuda:0'])
            source=short
        low=load_artifact(build_gptq(source,work,traces,'m3l4a8e8','m16l16a8e8',30000))
        high=load_artifact(build_gptq(source,work,traces,'m4l4a8e4','m16l16a8e4',24000))
        r35=load_script('140_build_round35');r35.SOURCE=source;r35.CALIBRATION=gold
        r35.rounding(high,'ar_200','cuda:0')
    # Freeze the 51 substitutions selected before the final comparison. Do not
    # retune on the evaluator sample or silently search for a different model.
    selected=frozen['selected']
    if any('.down_proj.' in name for name in selected):raise ValueError('protect_down selection changed')
    payload=hybrid(deployment(high),deployment(low),selected)
    report=write_container(payload,runtime_assets(source),out,target=20,candidate='b_budget_protect_down')
    report.update(selection='protect_down',selected=selected,
                  mode='packaging_only' if args.autoround_artifact else 'full_reproduction')
    out.with_name(out.name+'-compression-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if report['status']!='SIZE_PASS' or report['size_frac']>.20:
        raise RuntimeError('Final model exceeds the strict 20% budget; do not submit it')
