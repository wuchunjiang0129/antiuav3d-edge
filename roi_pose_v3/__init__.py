import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'roi_pose_v3/outputs'
OUT.mkdir(exist_ok=True)
sys.path.append(str(ROOT.parent/'deps'))
os.environ.update(TEMP=str(OUT), TMP=str(OUT), MPLCONFIGDIR=str(OUT), TORCH_HOME=str(OUT), OPENBLAS_NUM_THREADS='1')

def guard(event, args):
    if event == 'open':
        if not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            return
    elif event not in ('os.remove','os.rename','os.mkdir','os.rmdir'):
        return
    for path in args[:2 if event=='os.rename' else 1]:
        if isinstance(path,(str,bytes)) and os.fsdecode(path) != os.devnull:
            if not Path(os.fsdecode(path)).resolve().is_relative_to(OUT.parent):
                raise PermissionError(str(path))
sys.addaudithook(guard)
