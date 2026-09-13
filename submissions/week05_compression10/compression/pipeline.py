"""Portable adapter around the actual R14/R38/R39 training implementations.

All paths are supplied at runtime. The frozen calibration corpora are training
inputs, not decoder dependencies. Packaging-only mode is explicitly separate.
"""
import gc
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).parent


def load_script(name):
    spec=importlib.util.spec_from_file_location(name,HERE/'training'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def invoke(module, argv):
    original=sys.argv
    try:
        sys.argv=[module.__file__,*map(str,argv)]
        module.main()
    finally:
        sys.argv=original
    gc.collect()
    import torch
    if torch.cuda.is_available():torch.cuda.empty_cache()


def run(args):
    sys.path.insert(0,str(HERE/'vendor'))
    import torch
    from eaimath.week5_container import write_container
    from eaimath.frontier38 import atomic_json
    from compression.assets import runtime_assets
    source=args.checkpoint_path.resolve()
    out=args.output_path.resolve()
    if not source.is_dir() or not (source/'config.json').is_file():
        raise ValueError('checkpoint_path must be a local HF base directory; model_name is never downloaded')
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    if args.pack_learned:
        learned=args.pack_learned.resolve()
    else:
        data=args.calibration_dir.resolve()
        required=['r38/a_train512.jsonl','r38/a_val64.jsonl','r38/manifest.json',
                  'r39/a_train.jsonl','r39/a_val.jsonl','r39/manifest.json','shared.pt']
        if not args.prepared_source:required.append('traces.jsonl')
        missing=[str(data/p) for p in required if not (data/p).is_file()]
        if missing:raise FileNotFoundError('Supply the documented local calibration inputs before retraining:\n'+'\n'.join(missing))
        work=(args.work_dir or out.with_name(out.name+'-training')).resolve()
        work.mkdir(parents=True,exist_ok=True)
        # The selected release used brevity SFT followed by native four-layer
        # reconstruction, global codebook KD and 8192-context continuation.
        if not args.prepared_source:
            short=work/'short2500'
            if not (short/'config.json').exists():
                invoke(load_script('09_brevity_sft'),['--model',source,'--traces',data/'traces.jsonl',
                    '--out',short,'--epochs',1,'--batch-size',1,'--grad-accum',16,'--lr',5e-5,
                    '--lora-rank',16,'--lora-alpha',32,'--max-length',4096,'--max-trace-tokens',2500,
                    '--seed',6013,'--device',args.device])
            source=short
        r38=load_script('162_learn_round38_a')
        r38.SOURCE=source;r38.ROOT=work/'r38';r38.DATA=data/'r38';r38.EVIDENCE=work/'reports38'
        r38.ROOT.mkdir(parents=True,exist_ok=True)
        shared=torch.load(data/'shared.pt',map_location='cpu',weights_only=True)
        if not {'keep_ids','embedding_predictor'} <= shared.keys():raise ValueError('Missing predictor/vocabulary')
        shared_path=r38.ROOT/'shared.pt'
        if not shared_path.exists():torch.save(shared,shared_path)
        invoke(r38,['direct','--steps',512,'--length',1536,'--device',args.device])
        r39=load_script('170_train_round39_a')
        r39.SOURCE=source;r39.ROOT=work/'r39';r39.DATA=data/'r39';r39.EVIDENCE=work/'reports39'
        r39.A_PARENT=r38.ROOT/'artifacts/a_direct.pt'
        invoke(r39,['long_kd','--steps',1024,'--device',args.device])
        learned=r39.ROOT/'artifacts/a_long_kd.pt'
    payload=torch.load(learned,map_location='cpu',weights_only=True)
    if payload.get('format')!='eaimath-centroid-residual-v1':raise ValueError('Not the R39 learned-codebook format')
    deployment={k:payload[k] for k in ('format','entries','aliases','keep_ids','embedding_predictor')}
    report=write_container(deployment,runtime_assets(source),out,target=10,candidate='a_long_kd')
    atomic_json(out.with_name(out.name+'-compression-report.json'),report)
    print(json.dumps(report,indent=2))
    if report['status']!='SIZE_PASS':raise RuntimeError('Actual compressed representation exceeds864,000,000 bytes; not eligible')
