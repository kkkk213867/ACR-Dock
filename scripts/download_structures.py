#!/usr/bin/env python3
"""Download optional frozen structures from the project release, then unpack safely."""
import argparse,hashlib,json,tarfile,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--with-comparator',action='store_true');a=p.parse_args()
    assets=json.loads((ROOT/'data/assets.json').read_text())
    for name,record in assets.items():
        if name.startswith('comparator') and not a.with_comparator:continue
        destination=ROOT/'data'/name
        if not destination.exists():urllib.request.urlretrieve(record['url'],destination)
        digest=hashlib.sha256(destination.read_bytes()).hexdigest()
        if digest!=record['sha256']:raise ValueError('download checksum mismatch')
        with tarfile.open(destination,'r:*') as tar:
            for m in tar:
                path=(ROOT/m.name).resolve();path.relative_to(ROOT/'data')
                if not m.isfile():raise ValueError('archive contains a non-regular member')
                path.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(m) as source,path.open('wb') as target:
                    import shutil;shutil.copyfileobj(source,target)
        destination.unlink()
        print('Ready:',name)
if __name__=='__main__':main()
