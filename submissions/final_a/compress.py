"""Create the 10% Final checkpoint from a local compressed Week08 10% parent."""
import argparse
from pathlib import Path
from compression.pipeline import compress

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model_name',default='Qwen-3.5-4B')
    p.add_argument('--checkpoint_path',type=Path,required=True)
    p.add_argument('--output_path',type=Path,required=True)
    p.add_argument('--refit-teacher',type=Path,help='Optionally refit using the local historical short2500 BF16 teacher instead of the released learned factors')
    a=p.parse_args()
    compress(a.checkpoint_path.resolve(),a.output_path.resolve(),a.refit_teacher.resolve() if a.refit_teacher else None)
