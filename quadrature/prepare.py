"""Extract only numeric features and star ratings from a local Cookbook file."""
import csv
import json
import hashlib
import sys
import numpy as np
from pathlib import Path

if __name__=="__main__":
    raw=Path(sys.argv[1]).read_bytes()
    digest=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    print('Git blob',digest)
    with open(sys.argv[1],encoding='utf-8',newline='') as stream:
        rows=list(csv.DictReader(stream))
    X=np.asarray([json.loads(item['embedding']) for item in rows],dtype='<f4')
    assert X.shape==(1000,1536)
    assert hashlib.sha256(X.tobytes()).hexdigest()=='9f31b1da8eb0416eeb93f3d037b59e0527bee6bfb5c8307eb4f1641572cc6454', 'Input differs from the benchmark'
    X.tofile('vectors.f32')
    Path('stars.txt').write_text(' '.join(item['Score'] for item in rows)+'\n')
