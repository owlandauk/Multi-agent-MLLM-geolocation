"""Small CPU feasibility probe. No labels during OCR or region selection."""
from pathlib import Path
import csv,gzip,hashlib,io,json,re,subprocess
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageOps
import argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
CACHE=Path(__file__).resolve().parents[1]/'.replay_cache/geo_research_dec26/replay.json.gz'
def manifests(ds,directory,cache):
    with gzip.open(cache) as f:
        ids={r['id'] for r in json.load(f)[ds]['rows']}
    paths={hashlib.sha256(p.stem.encode()).hexdigest()[:20]:p for p in directory.glob('*.jpg')}
    if not ids or not ids<=paths.keys():
        raise ValueError(f"{directory} is missing {len(ids-paths.keys())} replay images")
    def size(p):
        with Image.open(p) as im:return max(im.size)
    lengths={k:size(paths[k]) for k in ids}
    small=sum(v<=500 for v in lengths.values())
    print(ds,len(ids),'long side',np.percentile(list(lengths.values()),[10,50,90]),'<=500',small,flush=True)
    if ds=='yfcc4k' and (len(ids)!=4536 or small==len(ids)):
        raise ValueError('Expected the 4,536-image server yfcc4k_b set, including its 500px fallbacks')
    for k in sorted(ids)[:256]:yield ds,k,paths[k]

def ocr(im):
    stream=io.BytesIO()
    im.save(stream,format='PNG')
    response=subprocess.run(['tesseract','stdin','stdout','-l','eng','--psm','11','tsv'],input=stream.getvalue(),check=True,capture_output=True,timeout=45)
    words=[]
    for r in csv.DictReader(io.StringIO(response.stdout.decode('utf8')),delimiter='\t',quoting=csv.QUOTE_NONE):
        if not r.get('text'):continue
        w=r['text'].strip('.,!?-:()[]').lower()
        if re.fullmatch('[a-z]{4,}',w) and float(r['conf'])>=75:
            words.append(w)
    return sorted(set(words))

def probe(item):
    ds,k,path=item
    with Image.open(path) as raw:
        im=ImageOps.grayscale(raw)
    w,h=im.size
    # Label-free local contrast region. Same 2x OCR scale as full frame control.
    windows=[]
    for i in [0,1,2]:
        for j in [0,1,2]:
            box=(i*w//4,j*h//4,(i+2)*w//4,(j+2)*h//4)
            x=np.asarray(im.crop(box),float)
            edges=(np.abs(np.diff(x,axis=1))>45).mean()
            windows.append((edges,box))
    crop=im.crop(max(windows)[1])
    def zoom(x):return x.resize((2*x.width,2*x.height),Image.Resampling.LANCZOS)
    return ds,k,[ocr(img) for img in (im,zoom(im),zoom(crop))],max(w,h)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--dataset',choices=['im2gps3k','yfcc4k'],default='im2gps3k')
    parser.add_argument('--images',type=Path)
    parser.add_argument('--cache',type=Path,default=CACHE)
    args=parser.parse_args()
    default=ROOT/'cvhci/Dataset/im2gps3ktest' if args.dataset=='im2gps3k' else Path('/srv/geo/yfcc4k/yfcc4k_b')
    jobs=list(manifests(args.dataset,args.images or default,args.cache))
    with ThreadPoolExecutor(4) as pool,open(args.output,'x') as f:
        for record in pool.map(probe,jobs):
            print(json.dumps(record),file=f,flush=True)
