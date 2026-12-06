"""S1/S7 shared E0 reconstruction. CPU only; no training or inference.
Inputs: existing team E0 score/gate NPZ, original MVTec-layout images and GT.
Output: validated compact final patch maps and packed 518x518 GT, not dense maps.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, platform, tempfile, sys, time
from pathlib import Path, PurePosixPath
import numpy as np
from PIL import Image
import PIL
import scipy
from scipy.ndimage import gaussian_filter
import torch
import sklearn
from sklearn.metrics import roc_auc_score

SIZE=518; SIGMA=4.; GRID=(28,28); GATE=.016
FIELDS=('field_class_reg8mix','field_class_reg32mix','field_class_reg8mix_refined','field_class_reg32mix_refined')
DATASETS={'MVTec':('bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper'.split()),'VisA':('candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum'.split()),'BTAD':['01','02','03'],'MPDD':'bracket_black bracket_brown bracket_white connector metal_plate tubes'.split(),'DAGM':[f'Class{i}' for i in range(1,11)],'DTD-Synthetic':'Blotchy_099 Fibrous_183 Marbled_078 Matted_069 Mesh_114 Perforated_037 Stratified_154 Woven_001 Woven_068 Woven_104 Woven_125 Woven_127'.split()}
EXT={'.png','.jpg','.jpeg','.bmp'}
VERSION='s1s7-common-v0.1'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def check(ok,msg):
    if not ok:raise ValueError(msg)

def sample_key(path,cat):
    # Only the exact final four path components are accepted, never basename alone.
    p=PurePosixPath(str(path).replace('\\','/')).parts
    check(len(p)>=4 and p[-4]==cat and p[-3]=='test',f'unexpected cached path: {path}')
    return '/'.join(p[-2:])

def index_samples(root,cat):
    base=Path(root)/cat;test=base/'test'; check(test.is_dir(),f'missing {test}')
    dirs=sorted(x for x in test.iterdir() if x.is_dir()); dirs=sorted(dirs,key=lambda x:(x.name!='good',x.name))
    samples=[]
    for d in dirs:
        for p in sorted(x for x in d.iterdir() if x.is_file() and x.suffix.lower() in EXT):
            bad=d.name!='good'; gt=None
            if bad:
                g=base/'ground_truth'/d.name
                gt=next((g/n for n in (p.stem+'_mask.png',p.stem+'.png',p.stem+'.bmp') if (g/n).is_file()),None)
                check(gt is not None,f'missing GT for {p}')
            samples.append((d.name+'/'+p.name,p,gt,int(bad)))
    check(len(samples)>0,f'no samples: {base}');return samples

def colour_fg(image,grid=GRID):
    # Equivalent to _colour_fg in the inspected zs_combine.py, default E0
    # parameters (12px border at grid*8, no dilation/probe); not an object GT.
    gh,gw=grid
    im=np.asarray(image.convert('RGB').resize((gw*8,gh*8)),np.float32)
    b=12
    fr=np.concatenate([im[:b].reshape(-1,3),im[-b:].reshape(-1,3),im[:,:b].reshape(-1,3),im[:,-b:].reshape(-1,3)])
    d=np.linalg.norm(im-np.median(fr,0),axis=-1)
    h,e=np.histogram(d,bins=128);pr=h/h.sum();c=.5*(e[1:]+e[:-1]);w0=np.cumsum(pr);w1=1-w0
    m0=np.cumsum(pr*c)/np.maximum(w0,1e-12)
    m1=((pr*c).sum()-np.cumsum(pr*c))/np.maximum(w1,1e-12)
    t=c[np.nanargmax(w0*w1*(m0-m1)**2)]
    return (d>t).reshape(gh,8,gw,8).max(axis=(1,3)).reshape(-1)

def upsample_map(patch,grid=GRID,size=SIZE,sigma=SIGMA):
    x=torch.from_numpy(np.asarray(patch,dtype=np.float32)).reshape(1,1,*grid)
    a=torch.nn.functional.interpolate(x,size=(size,size),mode='bilinear',align_corners=False)[0,0].numpy()
    return gaussian_filter(a,sigma=sigma) if sigma>0 else a

def iter_maps(cache,kind='final'):
    """Yields (sample_id, image_label, global_margin, pixel_score, bool GT)."""
    check(kind in ('final','raw','combined'),f'unknown map type {kind}')
    patches=cache[f'{kind}_patch']; bits=cache['gt_bits']; ids=cache['sample_ids']; labs=cache['labels']; gm=cache['global_margin']
    for i,p in enumerate(patches):
        m=np.unpackbits(bits[i],count=SIZE*SIZE).reshape(SIZE,SIZE).astype(bool)
        yield str(ids[i]),int(labs[i]),float(gm[i]),upsample_map(p),m

def exact_auc(positive, negative_sorted, chunk=500_000):
    """P(score+>score-) + 0.5 P(tie); negative_sorted must be ascending."""
    check(len(positive)>0 and len(negative_sorted)>0,'AUROC undefined: empty class')
    total=0
    for i in range(0,len(positive),chunk):
        a=positive[i:i+chunk];l=np.searchsorted(negative_sorted,a,'left');r=np.searchsorted(negative_sorted,a,'right');total+=int(l.sum(dtype=np.int64))+int(r.sum(dtype=np.int64))
    return total/(2*len(positive)*len(negative_sorted))

def pixel_auc(cache,scratch=None,kind='final'):
    # Disk-backed arrays; category-wise exact ranks, no all-category dense tensor.
    p_count=int(np.asarray(cache['gt_count'],dtype=np.int64).sum());n_count=len(cache['labels'])*SIZE*SIZE-p_count
    check(p_count>0 and n_count>0,'AUROC undefined')
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        p=np.memmap(Path(tmp)/'pos.bin',dtype='float32',mode='w+',shape=(p_count,));n=np.memmap(Path(tmp)/'neg.bin',dtype='float32',mode='w+',shape=(n_count,))
        ip=ineg=0
        for _,_,_,s,m in iter_maps(cache,kind):
            pp=s[m];nn=s[~m];p[ip:ip+len(pp)]=pp;n[ineg:ineg+len(nn)]=nn;ip+=len(pp);ineg+=len(nn)
        check(ip==p_count and ineg==n_count,'pixel count mismatch');n.sort(kind='quicksort');a=exact_auc(p,n);del p,n
    return a

def read_reference(path,cat):
    with open(path,encoding='utf-8-sig',newline='') as f: rows=[r for r in csv.DictReader(f) if r['category']==cat]
    check(len(rows)==1,f'{cat}: missing or duplicate reference row')
    r=rows[0];return {k:float(r[k]) for k in ['n_pos','n_neg','img_auroc','px_auroc']}

def build(data_root,cat,score_file,gate_file,reference_file,scratch=None,tolerance_pp=.001):
    start=time.monotonic(); samples=index_samples(data_root,cat)
    with np.load(score_file,allow_pickle=False) as s,np.load(gate_file,allow_pickle=False) as t:
        ids=[sample_key(p,cat) for p in s['paths']];gids=[sample_key(p,cat) for p in t['paths']]
        check(len(ids)==len(set(ids)),f'{cat}: duplicate score IDs');check(ids==gids==[x[0] for x in samples],f'{cat}: score/gate/dataset paths or order mismatch')
        check(tuple(s['grid'])==tuple(t['grid'])==GRID,f'{cat}: grid mismatch')
        labs=np.asarray(s['labels']);check(np.array_equal(labs,t['labels']) and np.array_equal(labs,[x[3] for x in samples]),f'{cat}: image label mismatch')
        if 'defect_types' in s:check(np.array_equal(s['defect_types'],[x[0].split('/')[0] for x in samples]),f'{cat}: defect type mismatch')
        raw=s['field_class'];global_margin=s['global_margin'];gate=t['glob_objsurf'].astype(np.float64)
        ff=[s[k] for k in FIELDS];check(all(x.shape==(len(ids),784) and np.isfinite(x).all() for x in [raw,*ff]),f'{cat}: invalid field shape or nonfinite scores')
        check(global_margin.shape==gate.shape==(len(ids),) and np.isfinite(global_margin).all() and np.isfinite(gate).all(),f'{cat}: invalid global score/gate')
        combo=np.mean(ff,axis=0)
    ref=read_reference(reference_file,cat);check(int(labs.sum())==ref['n_pos'] and len(labs)-int(labs.sum())==ref['n_neg'],f'{cat}: reference sample counts mismatch')
    fg=[];bits=[];counts=[];manifest=[]
    for key,p,g,lab in samples:
        with Image.open(p) as im: native_size=im.size;fg.append(colour_fg(im))
        if g is None: m=np.zeros((SIZE,SIZE),bool);native_count=0
        else:
            with Image.open(g) as mm:
                check(mm.size==native_size,f'{cat}/{key}: original image/GT size mismatch ({native_size}, {mm.size})')
                gm=mm.convert('L');native_count=int(np.count_nonzero(np.asarray(gm)));m=np.asarray(gm.resize((SIZE,SIZE),Image.Resampling.NEAREST))>0
        bits.append(np.packbits(m.ravel()));counts.append(int(m.sum()));manifest.append(dict(sample_id=key,image_sha256=sha(p),gt_sha256=sha(g) if g else None,original_wh=list(native_size),image_label=lab,native_gt_count=native_count,eval_gt_count=int(m.sum())))
    fg=np.stack(fg);effective=fg|(gate<GATE)[:,None];final=np.where(effective,combo,combo.min(axis=1,keepdims=True)).astype(np.float32)
    cache=dict(sample_ids=np.array(ids),labels=labs.astype(np.uint8),global_margin=global_margin,gate_margin=gate,colour_fg=fg,effective_fg=effective,raw_patch=raw,combined_patch=combo,final_patch=final,gt_bits=np.stack(bits),gt_count=np.array(counts,dtype=np.int64),grid=np.array(GRID),pixel_size=np.array(SIZE),sigma=np.array(SIGMA),protocol_version=np.array(VERSION))
    ia=100*roc_auc_score(labs,global_margin);pa=100*pixel_auc(cache,scratch)
    empty=[r['sample_id'] for r in manifest if r['image_label'] and not r['eval_gt_count']]
    report=dict(category=cat,protocol_version=VERSION,reference=ref,computed={'img_auroc':ia,'px_auroc':pa},difference_pp={'img_auroc':ia-ref['img_auroc'],'px_auroc':pa-ref['px_auroc']},tolerance_pp=tolerance_pp,pass_baseline=abs(ia-ref['img_auroc'])<=tolerance_pp and abs(pa-ref['px_auroc'])<=tolerance_pp,n_images=len(ids),n_empty_abnormal_gt=len(empty),empty_abnormal_gt=empty,n_gate_exempt=int((gate<GATE).sum()),n_positive_pixels=int(sum(counts)),source_sha256={'score':sha(score_file),'gate':sha(gate_file),'reference':sha(reference_file),'common_code':sha(Path(__file__))},software={'python':platform.python_version(),'numpy':np.__version__,'pillow':PIL.__version__,'scipy':scipy.__version__,'torch':torch.__version__,'sklearn':sklearn.__version__},seconds=time.monotonic()-start,manifest=manifest)
    return cache,report

def save(cache,report,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    check(not (out/'common.npz').exists() and not (out/'validation.json').exists(),f'output exists: {out}; choose a new run directory')
    if report['pass_baseline']:
        np.savez_compressed(out/'common.npz',**cache);report['common_sha256']=sha(out/'common.npz')
    (out/'validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')

def load_validated(out):
    """S1/S7 consumers must load through here (with context manager)."""
    out=Path(out);r=json.loads((out/'validation.json').read_text(encoding='utf-8'))
    check(r['pass_baseline'] and r['protocol_version']==VERSION,'unvalidated/incompatible common cache')
    check(sha(out/'common.npz')==r['common_sha256'],'common cache hash mismatch')
    return np.load(out/'common.npz',allow_pickle=False)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--drive-root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--scratch',type=Path);ap.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));ap.add_argument('--categories',nargs='+');ap.add_argument('--threads',type=int,default=2);ap.add_argument('--data-root',type=Path,help='override dataset root for single dataset');ap.add_argument('--e0-root',type=Path,help='override E0 root for single dataset');args=ap.parse_args()
    if args.categories or args.data_root or args.e0_root:check(len(args.datasets)==1,'overrides/categories require one dataset')
    check(not args.out.exists(),'use a new output directory; original files must not be overwritten');args.out.mkdir(parents=True)
    if args.scratch:args.scratch.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads); rows=[]
    for ds in args.datasets:
        cats=args.categories or DATASETS[ds];check(set(cats)<=set(DATASETS[ds]),'unknown category')
        data=args.data_root or args.drive_root/'datasets'/('mvtec_anomaly_detection' if ds=='MVTec' else ds)
        e0=args.e0_root or args.drive_root/'results'/ds/'E0_reproduce'
        for cat in cats:
            try:
                c,r=build(data,cat,e0/'scores'/f'{cat}.npz',e0/'foreground_gate_cache'/f'{cat}.npz',e0/'paper_comparison.csv',args.scratch)
                r['dataset']=ds;save(c,r,args.out/ds/cat);row={k:r[k] for k in ['dataset','category','pass_baseline','n_images','n_empty_abnormal_gt','seconds']};row.update({f'{k}_pp':v for k,v in r['difference_pp'].items()});del c
            except Exception as exc:row=dict(dataset=ds,category=cat,pass_baseline=False,error=f'{type(exc).__name__}: {exc}')
            rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
            (args.out/'status.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
    return 0 if all(r['pass_baseline'] for r in rows) else 1

if __name__=='__main__':sys.exit(main())
