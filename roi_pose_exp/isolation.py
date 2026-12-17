from pathlib import Path
import json, hashlib
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'roi_pose_exp/outputs'
def snapshot():
    return {str(p.relative_to(ROOT)):[p.stat().st_mtime_ns,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()] for d in ROOT.iterdir() if d.name!='roi_pose_exp' for p in ([d] if d.is_file() else d.rglob('*')) if p.is_file()}
if __name__=='__main__':
    with (OUT/'before.json').open('x') as f: json.dump(snapshot(),f)
