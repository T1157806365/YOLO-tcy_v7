#!/usr/bin/env python3
"""YOLO-tcy_v7: generate five isolated UAV-CB suites from the machine's actual best YAML."""
import argparse, copy, csv, datetime as dt, fcntl, hashlib, json, math, os, shutil
import subprocess, sys, tempfile
from pathlib import Path
import yaml

BASE=Path("configs/experiments/AOPF/27_AOPF_EQ640_Full_seed42_best.yaml")
OLD=Path("runs/aopf/yolo26s_UAVCB_27_Base_EQ1920_100e_seed42")
C=Path("configs/experiments/UAVCB_Paper")
O=Path("runs/UAV-CB")
GROUPS={"02":"02_Overall","03":"03_Resolution","04":"04_ACRI","05":"05_AOPF","07":"07_CrossResolution"}
MONO={"H1":640,"H1b":1280,"H2":1920}
TITLES={
"M0":"Base_Add640","M1":"Only_ACRI","M2":"Only_AOPF","M3":"Full",
"H1":"RGB640","H1b":"RGB1280","H2":"RGB1920","H3b":"Base_EQ1280","H4":"Base_EQ1920",
"H5":"Fixed_Top2_Add","H6":"Adaptive_Top2_Add",
"R1":"Fixed_Top2","R2":"NoCMI","R3":"Fixed_Scale","R4":"No_Uncertainty_Margin",
"R5":"Plain_Top2","R6":"No_GT_Assist",
"F1":"No_Native_Sampling","F2":"No_Content_Route","F3":"No_Match_Evidence"}
SW={"R1":["use_adaptive_scale","use_complementary_selection"],"R2":["use_cross_modal_interaction"],
    "R3":["use_adaptive_scale"],"R4":["use_uncertainty"],"R5":["use_complementary_selection"],
    "R6":["use_gt_assist"],"F1":["use_native_sampling"],"F2":["use_content"],"F3":["use_match_evidence"]}
JOBS={"02":"M0 M1 M2 M3","03":"H1 H1b H2 H3 H3b H4 H5 H6 H7 H8","04":"R1 R2 R3 R4 R5 R6 M3",
      "05":"F1 F2 F3 M1 M3","07":"M1 F1 M3"}
REF={"H3":"M0","H7":"M1","H8":"M3"}
DIAG="aopf_no_metadata aopf_shuffled_metadata aopf_same_level aopf_uniform_route rgb_only shuffled_tir resize_add".split()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def stamp():return dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
def yread(p):
    c=yaml.safe_load(Path(p).read_text(encoding="utf8"))
    c.pop("traincc",None)
    return c
def dump(x):return json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=str)+"\n"
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(dump(x),encoding="utf8")
def digest(f):
    h=hashlib.sha256()
    with open(f,'rb') as fp:
        for chunk in iter(lambda:fp.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def group(k):return {"M":"02","H":"03","R":"04","F":"05"}[k[0]]
def name(k):return k+"_"+TITLES[k]
def run(c):return Path(c["output"]["project"])/c["output"]["name"]
def cfgfile(g,i):
    k=REF.get(i,i)
    return C/GROUPS[g]/(i+"_"+TITLES[k]+".yaml")
def make_cfg(b,mono,k,h4):
    c=copy.deepcopy(b)
    m,d,t=c["model"],c["data"],c["train"]
    t['device']=7
    dest=O/GROUPS[group(k)]
    if k in MONO:
        c=copy.deepcopy(mono)
        c["model"].update(name=m['name'],pretrained=True,weights="auto")
        c["data"].update(dataset="uavcb",modality="rgb",yaml=d['rgb'])
        size=MONO[k]
        bs={640:16,1280:4,1920:2}[size]
        c['train'].update({key:t[key] for key in ("epochs","seed","workers","optimizer","lr0","lrf","momentum","weight_decay","amp","deterministic")})
        c['train'].update({key:b['loss'][key] for key in ("box","cls","dfl")})
        c['train'].update(imgsz=size,batch=bs,device="7",nbs=t['batch']*t['accumulate'],rect=False,multi_scale=0.0)
        c["eval"].update(split='test',device='0',batch=min(4,bs),imgsz=size,conf=b['eval']['conf'],max_det=b['eval']['max_det'])
        dest=dest/"mono"
    elif k=="H4":
        c=copy.deepcopy(h4)
        c['train']['device']=7
    else:
        if k in ("M0","M2","H3b"):
            m['use_acri']=False
            d["rgb_imgsz"]=640
            c['loss']['proposal']=0.0
        if k in ("M0","M1","H3b","H5","H6"):m['use_aopf']=False
        if k=="H3b":
            m["local_input"]=1280
            d.update(rgb_imgsz=1280,rgb_semantic_imgsz=1280,tir_imgsz=1280)
            m['aopf']['roi_chunk']=1
            t.update(batch=2,accumulate=16,val_batch=1)
        if k in ("H5","H6"):
            m['acri']['use_complementary_selection']=False
            if k=="H5":m['acri'].update(use_adaptive_scale=False,fixed_rgb_crop=640)
        for flag in SW.get(k,[]):
            a=m['aopf' if k.startswith('F') else 'acri']
            require(a.get(flag) is True,f"源文件 {flag} 已关闭，无法构造 {k} 单因素消融")
            a[flag]=False
        if k in ('R1','R3'):m['acri']['fixed_rgb_crop']=640
    c["output"].update(project=str(dest),name=name(k)+"_100e_seed42")
    return c

def read_h4():
    weights=OLD/'weights/best.pt'
    require(weights.is_file(),f"找不到 H4 原权重 {weights}，不会自动改成训练")
    p=OLD/'config.json'
    if p.is_file(): c=json.loads(p.read_text())
    else:
        import torch
        c=torch.load(weights,map_location='cpu',weights_only=False)['config']
    c.pop("traincc",None)
    m,d=c["model"],c["data"]
    require(not m["use_acri"] and not m["use_aopf"] and
        m["local_input"]==d["rgb_imgsz"]==d["rgb_semantic_imgsz"]==d["tir_imgsz"]==1920
        and c["train"]["seed"]==42 and c["train"]["epochs"]==100 and m['name']=='yolo26s',
        "H4 与预期的 EQ1920 Base seed42 不符")
    return c
def do_copy(src,dest):
    require(src.resolve()!=dest.resolve(),"H4 源与目标不能相同")
    if dest.exists():
        f=dest/".copied_H4.json"
        require(f.is_file() and json.loads(f.read_text())['source']==str(src.resolve()) and
                digest(src/'weights/best.pt')==digest(dest/'weights/best.pt')==json.loads(f.read_text())['best_sha256'],
                f"H4 目标已存在且来源或校验不符 {dest}，未覆盖")
        print("[保留已有 H4]",dest);return
    dest.parent.mkdir(parents=True,exist_ok=True)
    def hashes(p):
        files={}
        for f in p.rglob('*'):
            require(not f.is_symlink(),f"复制前请检查软链接 {f}")
            if f.is_file():files[str(f.relative_to(p))]=digest(f)
        return files
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.stage_H4_') as td:
        temp=Path(td)/"run"
        print("[完整复制并校验]",src,"->",dest,flush=True)
        h=hashes(src)
        shutil.copytree(src,temp,symlinks=True)
        require(h==hashes(temp),"H4 复制校验失败")
        save(temp/".copied_H4.json",dict(source=str(src.resolve()),best_sha256=h["weights/best.pt"],files=h))
        require(not dest.exists(),"H4 目录冲突")
        temp.rename(dest)

SHELL="""#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../.."
exec python -u "$here/../suite.py" run @G@ @ACT@ "$@"
"""
ALL="""#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
GPU="${TRAIN_GPU:-7}" bash "$here/train.sh" "$@"
GPU="${TEST_GPU:-0}" bash "$here/test.sh" "$@"
"""
START="""#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../.."
case "${1:-}" in train|test|val|check|resume|all) act=$1; shift;; *) echo 'start.sh train|val|test|check|resume|all [IDs]'; exit 2;; esac
mkdir -p logs pid
job="UAVCB_@G@_${act}_$(date +%Y%m%d_%H%M%S)_$$"
nohup bash "$here/$act.sh" "$@" >"logs/$job.log" 2>&1 </dev/null &
p=$!
echo "$p" > "pid/$job.pid"
echo "PID $p   tail -F logs/$job.log"
"""
def install(dry):
    for f in (BASE,'mono_yolo_baseline/config.yaml','train.py','val.py','engine/runner.py','engine/config.py'):
        require(Path(f).is_file(),f"请在 YOLO-tcy_v7 根目录运行，缺少 {f}")
    b=yread(BASE);m=b['model'];a=m['aopf'];d=b['data'];t=b['train']
    require(m['name']=='yolo26s' and m['use_acri'] and m['use_aopf'] and m['local_input']==640 and
            d['rgb_imgsz']==1920 and d['rgb_semantic_imgsz']==d['tir_imgsz']==640 and
            t['seed']==42 and t['epochs']==100 and t['batch']*t['accumulate']==32,"请核对 best.yaml 的模型、输入、seed42、100轮及等效 batch 32")
    sig=[a[k]['spatial_sigma'] for k in ('p3','p4','p5')]+[a['cross_level_sigma']]
    print("[唯一母版]",BASE,"\n[P3/P4/P5/cross]",sig)
    if sig!=[2.4,1.2,1.2,1.2]:print("[提醒] 与 HP26 不同。按本机 best.yaml 原值生成，不自动改 Sigma。")
    h4=read_h4()
    require(all(h4['data'][k]==d[k] for k in ('rgb','tir','pair_mode')),'H4 数据路径或配对方式与母版不一致，请核对')
    mono=yread("mono_yolo_baseline/config.yaml")
    configs={k:make_cfg(b,mono,k,h4) for k in TITLES}
    files={C/'suite.py':Path(__file__).read_text(), C/'README.md':GUIDE}
    meta=dict(base=str(BASE),base_sha256=digest(BASE),sigma=sig,source_h4=str(OLD),groups=JOBS,refs=REF)
    files[C/'manifest.json']=dump(meta)
    for g,ids in JOBS.items():
        sub=C/GROUPS[g]
        for act in ('train','test','val','check','resume','start','all'):
            files[sub/(act+'.sh')]=(START if act=='start' else ALL if act=='all' else SHELL).replace('@G@',g).replace('@ACT@',act)
        for i in ids.split():
            k=REF.get(i,i);c=configs[k]
            cmds=["# 在 v7 根目录分段执行","conda activate tcy","cd /mnt/sda/taochangyong/Projects/Model/YOLO-tcy_v7",
                  f"GPU=7 bash {sub}/train.sh {i}",f"GPU=0 bash {sub}/val.sh {i}",f"GPU=0 bash {sub}/test.sh {i}"]
            if g=='07':cmds.append(f"# 全组自然分层及退化对照使用 GPU=0 bash {sub}/test.sh")
            value='# '+i+' -> '+str(run(c))+'\ntraincc: |\n'+''.join('  '+s+'\n' for s in cmds)+yaml.safe_dump(c,sort_keys=False,allow_unicode=True)
            files[cfgfile(g,i)]=value
        print(GROUPS[g],ids,'->',O/GROUPS[g])
    for p,s in files.items():
        require(not p.exists() or (p.is_file() and p.read_text()==s),f"同名文件内容不同，未覆盖 {p}")
    if dry:
        print("[预览] 不写入、不复制、不启动训练。H4 ->",run(configs['H4']));return
    do_copy(OLD,run(configs['H4']))
    for p,s in files.items():
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            with p.open('x',encoding='utf8') as f:f.write(s)
            if p.suffix=='.sh':p.chmod(0o755)
    for folder in GROUPS.values():(O/folder).mkdir(parents=True,exist_ok=True)
    print("[完成] 配置已生成，H4 已校验。未启动训练。",C)

def checked_config(path):
    """Keep v7 validation. Enable only no-ACRI/no-AOPF whole-frame grids in this process."""
    from engine.config import load_cfg
    cfg=yread(path)
    m,d=cfg['model'],cfg['data']
    size=m['local_input']
    if size==640:return load_cfg(path)
    require(not m["use_acri"] and not m["use_aopf"] and
            size==d["rgb_imgsz"]==d["rgb_semantic_imgsz"]==d["tir_imgsz"] and size in (1280,1920),
            "只允许 EQ1280/1920 整图 Base")
    ref=copy.deepcopy(cfg)
    ref['model']['local_input']=640
    ref['data'].update(rgb_imgsz=640,rgb_semantic_imgsz=640,tir_imgsz=640)
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/"check.yaml"
        p.write_text(yaml.safe_dump(ref))
        parsed=load_cfg(p)
    parsed['model']['local_input']=size
    parsed['data'].update(rgb_imgsz=size,rgb_semantic_imgsz=size,tir_imgsz=size)
    require(parsed==cfg,"整图配置归一化后不一致")
    return parsed

def worker(action,g,i,gpu,where):
    from engine import runner as r
    path=cfgfile(g,i)
    cfg=checked_config(path)
    size=cfg["model"]["local_input"]
    w=run(cfg)/'weights'
    if size!=640:
        # Only active inside this child. Match EQ1920's train, val and test scaleup.
        original=r.make_loader
        def fullgrid(*args,**kwargs):
            loader,sampler=original(*args,**kwargs)
            loader.dataset.scaleup=True
            return loader,sampler
        r.make_loader=fullgrid
        r.load_cfg=lambda path=path: checked_config(path)
        print('[整图 Add]',size,'scaleup=True')
    if action=='check':
        if size>640:
            for split in ('train','val','test'):
                ds=r.make_loader(cfg,split,1,0)[0].dataset
                sample=ds[0]
                for key in ('rgb_img','rgb_semantic_img','tir_img'):
                    require(tuple(sample[key].shape[-2:])==(size,size),key+" 尺寸错误")
                require(abs(sample['tir_ratio_pad']['ratio']-size/max(sample['tir_ori_shape']))<1e-5,
                        'TIR 放大倍率错误')
                print(f"[{split}] RGB / TIR {size}，TIR ratio_pad",sample['tir_ratio_pad'])
        if i=='H4':
            import torch
            ck=torch.load(w/'best.pt',map_location='cpu',weights_only=False)
            require(all(ck['config'][key]==cfg[key] for key in ('model','data')),'H4 权重配置不匹配')
        print('[配置通过]',path);return
    args=['--cfg',str(path),'--device',gpu]
    if action in ('train','resume'):
        if action=='resume':args+=['--resume',str(w/'last.pt')]
        sys.argv=['train.py']+args
        r.train_main()
        return
    batch=1 if size>640 else 4
    modes=['full']+(DIAG if g=='05' and i=='M3' else [])
    for mode in modes:
        dest=Path(where)/i/mode
        sys.argv=['val.py']+args+['--weights',str(w/'best.pt'),'--split',action,'--batch',str(batch),
               '--workers','4','--warmup','10','--plots','--diagnostic',mode,'--save-dir',str(dest)]
        # UAVCB_AUTO_SON_V1
        model = cfg["model"]
        use_son = (action in ("val", "test") and mode == "full"
                   and model["use_acri"] and model["use_aopf"]
                   and os.environ.get("UAVCB_SON_LEAN", "1") != "0")
        if use_son:
            sys.argv.extend(["--son-lean", "--son-chunk", "8"])
        print(f"[UAVCB] {g}/{i} {action} GPU={gpu} mode={mode} "
              f"warmup=10 backend={'son_lean chunk=8' if use_son else 'reference'}",
              flush=True)
        r.val_main()
    if g=='03' and i in ('H7','H8'):
        detail_test(r,cfg,action,gpu,Path(where)/i)

def load_eval(r,cfg,gpu):
    dev=r.select_device(gpu)
    net=r.Detector(cfg,pretrained=False).to(dev)
    ck=r.load_model_weights(net,run(cfg)/'weights/best.pt',cfg)
    net.eval();net.set_epoch(ck['epoch'])
    return net,dev

def degrade(loader,modality,target):
    """Apply area-downsample and bilinear restore only within unpadded valid content."""
    import cv2, torch
    for raw in loader:
        batch=dict(raw)
        key=modality+'_img'
        imgs=batch[key]=raw[key].clone()
        for j,rp in enumerate(batch[modality+'_ratio_pad']):
            h0,w0=batch[modality+'_ori_shape'][j]
            x,y=map(int,rp['pad'])
            h,w=round(h0*rp['ratio']),round(w0*rp['ratio'])
            require(0<target<=max(h,w),f"目标长边 {target} 超出有效图像 {w}x{h}")
            patch=imgs[j,:,y:y+h,x:x+w]
            a=patch.permute(1,2,0).contiguous().numpy()
            scale=target/max(h,w)
            dims=(max(1,round(w*scale)),max(1,round(h*scale)))
            b=cv2.resize(a,dims,interpolation=cv2.INTER_AREA)
            a=cv2.resize(b,(w,h),interpolation=cv2.INTER_LINEAR)
            if a.ndim==2:a=a[:,:,None]
            patch.copy_(torch.from_numpy(a).permute(2,0,1))
        yield batch
def score(r,net,loader,dev,cfg,out,label,split):
    rep=r.evaluate(net,loader,dev,cfg,benchmark=False)
    rep.update(condition=label,split=split,checkpoint=str(run(cfg)/'weights/best.pt'),inference_backend='reference')
    save(out/label/'summary.json',rep)
    print(f"[{label}] n={rep['images']} AP50:95={100*rep['AP5095']:.4f}")
    return rep
def detail_test(r,cfg,split,gpu,out):
    net,dev=load_eval(r,cfg,gpu)
    loader,_=r.make_loader(cfg,split,4,4)
    for n in (640,1280):
        score(r,net,degrade(loader,'rgb',n),dev,cfg,out,'RGB_detail_'+str(n),split)

def cut_groups(reference,other,op):
    import numpy as np
    a,b=map(float,np.quantile(list(reference.values()),[1/3,2/3]))
    def label(v):return 'low' if v<=a else 'medium' if v<=b else 'high'
    grouped={k:[] for k in ('low','medium','high')}
    for key,value in other.items():grouped[label(value)].append(key)
    save(op/'sampling_groups.json',dict(definition='absolute log2 of geometric mean RGB/TIR nominal sampling ratio, first ROI',
         train_cuts=[a,b],train=reference,split=other,groups=grouped))
    if not all(grouped.values()):print('[注意] 分位点重复或分布偏移，空档不计分')
    return grouped

def gap_values(r,net,cfg,split,dev):
    import torch
    from models.aopf import sampling_metadata
    d=cfg["data"]
    ds=r.build_rsdt_dataset(rgb_yaml=d['rgb'],tir_yaml=d['tir'],split=split,
            rgb_high_imgsz=d['rgb_imgsz'],rgb_semantic_imgsz=d['rgb_semantic_imgsz'],tir_imgsz=d['tir_imgsz'],
            pair_mode=d['pair_mode'],augment=False,strict_pair=True)
    ds.scaleup=False
    loader=r.DataLoader(ds,batch_size=4,shuffle=False,num_workers=4,collate_fn=ds.collate_fn)
    values={}
    with torch.inference_mode():
        for batch in r.tqdm(loader,desc='固定 Full 提议分组 '+split):
            batch=r.preprocess_batch(batch,dev)
            with r.autocast_context(dev,cfg['train']['amp']):
                _,x=net.encode(batch,False)
            md=sampling_metadata(batch,x['p'],x['tir_extent'],cfg['model']['local_input'])
            gap=(md['rgb']/md['tir']).log2().mean(1).abs().reshape(len(batch['rgb_path']),-1)[:,0]
            for key,v in zip(batch['rgb_path'],gap.cpu().tolist()):
                require(str(key) not in values and math.isfinite(v),'分组样本路径重复或采样比异常')
                values[str(key)]=v
            del x,_
    require(len(values)==len(ds)>0,'分组数量错误')
    return values

def cross(split,gpu,folder,ids):
    from engine import runner as r
    grouped={}
    if 'M3' in json.loads((folder/'checkpoints.json').read_text()):
        cfg=checked_config(cfgfile('07','M3'))
        net,dev=load_eval(r,cfg,gpu)
        train=gap_values(r,net,cfg,'train',dev)
        other=gap_values(r,net,cfg,split,dev)
        grouped=cut_groups(train,other,folder)
        del net
    else:
        print('[跳过] M3 未就绪，保留 TIR 退化测试，暂不做采样差异分组',flush=True)
    for i in ids:
        cfg=checked_config(cfgfile('07',i))
        net,dev=load_eval(r,cfg,gpu)
        loader,_=r.make_loader(cfg,split,4,4)
        ds=loader.dataset
        index={str(s['rgb_path']):j for j,s in enumerate(ds.samples)}
        require(len(index)==len(ds) and (not grouped or index.keys()==other.keys()),'当前划分与固定分组图像不一致')
        dest=folder/i
        score(r,net,loader,dev,cfg,dest,'TIR_native',split)
        for n in (320,160):
            score(r,net,degrade(loader,'tir',n),dev,cfg,dest,'TIR_long_'+str(n),split)
        for band,keys in grouped.items():
            if keys:
                sub=r.DataLoader(ds,batch_size=4,sampler=[index[k] for k in keys],num_workers=4,collate_fn=ds.collate_fn)
                score(r,net,sub,dev,cfg,dest,'Gap_'+band,split)
        del net,loader

def finished(k,c):
    path=run(c)
    if not (path/'weights/best.pt').is_file():return False
    if k=='H4':return (path/'.copied_H4.json').is_file()
    if k in MONO:
        f=path/'results.csv'
        if not f.is_file():return False
        with f.open(encoding='utf-8-sig') as fp:
            rows=list(csv.reader(fp))
        return len(rows)>=1+c['train']['epochs'] and int(float(rows[-1][0]))>=c['train']['epochs']
    f=path/'history.jsonl'
    if not f.is_file():return False
    local=json.loads((path/'config.json').read_text())
    require(all(local[key]==c[key] for key in ('model','data','augment','loss')) and
        {x:v for x,v in local['train'].items() if x!='device'}=={x:v for x,v in c['train'].items() if x!='device'},
        '旧运行配置与本次不同 '+str(path))
    epochs={int(json.loads(line)['epoch']) for line in f.read_text().splitlines() if line.strip()}
    return set(range(1,c['train']['epochs']+1))<=epochs

def collect(folder):
    rows=[]
    for f in sorted(folder.rglob('summary.json')):
        j=json.loads(f.read_text())
        rows.append([str(f.parent.relative_to(folder)),j.get('images')]+
            [round(j[key]*100,5) for key in ('P','R','AP50','AP75','AP5095')]+
            [j.get(k) for k in ('FPS','params_M','Full_FLOPs_G','joint_coverage','rgb_top1_coverage','rgb_topk_coverage','roi2_exclusive_coverage','inference_backend','warmup','son_chunk')])
    for f in sorted(folder.glob('*/baseline_metrics.json')):
        j=json.loads(f.read_text())
        rows.append([f.parent.name,'']+[j[k+'_pct'] for k in ('P','R','AP50','AP75','AP5095')]+['',j.get('params_M'),'','','','','','mono','',''])
    with (folder/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow('condition images P_pct R_pct AP50_pct AP75_pct AP5095_pct FPS params_M Full_GFLOPs joint_fraction top1_fraction top2_fraction roi2_exclusive_fraction inference_backend warmup son_chunk'.split())
        w.writerows(rows)
    print('[汇总]',folder/'results.csv')

def call(args):
    print('+',*map(str,args),flush=True)
    subprocess.run([sys.executable,'-u',*map(str,args)],check=True)

def mono_job(act,path,c,gpu,where,i):
    ck=run(c)/'weights'
    common=['--cfg',path,'--device',gpu]
    if act in ('train','resume','check'):
        extra=['--dry-run'] if act=='check' else []
        if act=='resume':common=['--resume',ck/'last.pt','--device',gpu]
        call(['-m','mono_yolo_baseline.train',*common,*extra])
    else:
        prefix=i+'_'+where.name
        call(['-m','mono_yolo_baseline.val',*common,'--split',act,'--weights',ck/'best.pt',
              '--imgsz',c['train']['imgsz'],'--name',prefix])
        results=list((Path(c['output']['project']).parent/'evaluation').glob(prefix+'*/baseline_metrics.json'))
        require(len(results)==1,"找不到唯一的单模态测试结果 "+prefix)
        (where/i).mkdir(parents=True,exist_ok=True)
        shutil.copy2(results[0],where/i/results[0].name)
        save(where/i/'source.json',dict(original=str(results[0])))

# UAVCB_READY_ONLY_V1
def pending_reason(k,c):
    target=run(c)
    weights=target/'weights/best.pt'
    if not weights.is_file() or weights.stat().st_size==0:
        return "缺少有效的 weights/best.pt"
    if k=='H4':
        return None if finished(k,c) else "缺少 H4 复制记录"
    total=int(c["train"]["epochs"])
    if k in MONO:
        f=target/'results.csv'
        if not f.is_file():return "缺少单模态 results.csv"
        with f.open(encoding='utf-8-sig',newline='') as fp:
            rows=csv.reader(fp)
            header=[v.strip().lower() for v in next(rows,[])]
            if "epoch" not in header:return "results.csv 缺少 epoch 列"
            col=header.index("epoch")
            epochs=set()
            for row in rows:
                if not row or not any(s.strip() for s in row):continue
                if len(row)!=len(header) or any(not s.strip() for s in row):
                    return "results.csv 记录尚未完整写入"
                v=float(row[col])
                if not v.is_integer():return "epoch 记录异常"
                epochs.add(int(v))
        start=0 if 0 in epochs else 1
        progress=len(epochs.intersection(range(start,start+total)))
        return None if progress==total else f"训练记录 {progress}/{total} 轮"
    if not (target/'history.jsonl').is_file():return "缺少 history.jsonl"
    if not (target/'config.json').is_file():return "缺少 config.json"
    if finished(k,c):return None
    history=(target/'history.jsonl').read_text(encoding='utf-8').splitlines()
    epochs={int(json.loads(line)['epoch']) for line in history if line.strip()}
    progress=len(epochs.intersection(range(1,total+1)))
    return f"训练记录 {progress}/{total} 轮"


def execute(g,act,ids):
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONHASHSEED='42',V7_STRICT_REPRO='1')
    testing=act in ('val','test')
    gpu=os.environ.get('GPU','0' if testing else '7')
    require(gpu.isdecimal(),"GPU 应为单张可见卡的编号")
    all_ids=JOBS[g].split()
    ids=ids or all_ids
    if g=='07' and not testing and 'M3' not in ids:ids=ids+['M3']
    require(set(ids)<=set(all_ids) and len(ids)==len(set(ids)),"可选 ID "+JOBS[g])
    folder=O/GROUPS[g]
    (O/'.locks').mkdir(parents=True,exist_ok=True)
    lock=(O/'.locks'/('GPU'+gpu+'.lock')).open('a')
    if act!='check':
        print(f"[排队] 本套脚本 GPU {gpu}，同卡串行",flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
    tag=stamp()
    where=folder/'evaluation'/act/tag
    if testing:where.mkdir(parents=True,exist_ok=False)
    print('[任务]',g,act,ids,'GPU',gpu,'目录',folder,flush=True)
    refs={}
    skipped={}
    for i in ids+(['M3'] if g=='07' and testing and 'M3' not in ids else []):
        p=cfgfile(g,i); k=REF.get(i,i)
        c=yread(p)
        require(c==yread(cfgfile(group(k),k)),f"{i} 与引用的 {k} 配置不一致")
        target=run(c)
        require(target.resolve().is_relative_to(O.resolve()) and target.name==name(k)+'_100e_seed42','输出路径不符')
        if testing:
            try:
                reason=pending_reason(k,c)
            except (OSError,ValueError,TypeError,KeyError,IndexError,csv.Error,RuntimeError) as exc:
                reason=f"无法确认训练已完成，{exc}"
            if reason:
                skipped[i]=dict(reason=reason,run=str(target))
                print(f"[跳过] {i}  {reason}  {target}",flush=True)
                continue
        refs[i]=str(target)
    if testing:
        ids=[i for i in ids if i in refs]
        save(where/'skipped.json',skipped)
        save(where/'checkpoints.json',refs)
        print("[本轮评估]",ids,"[跳过]",list(skipped),"[目录]",where,flush=True)
        if not ids:
            print("[结束] 没有已完成的实验，不启动评估。",flush=True)
            return
    save(folder/'sources.json',{i:str(run(yread(cfgfile(g,i)))) for i in all_ids})
    if g=='07' and testing:
        call([C/'suite.py','cross',act,gpu,where,*ids])
    else:
        for i in ids:
            k=REF.get(i,i);p=cfgfile(g,i);c=yread(p);target=run(c)
            with (O/'.locks'/(k+'.lock')).open('a') as lk:
                fcntl.flock(lk,fcntl.LOCK_EX)
                if act in ('train','resume'):
                    if finished(k,c):
                        print('[复用已完成]',i,target,flush=True);continue
                    require(i!='H4','H4 仅允许复制，不会重训。请核对复制目录')
                    exists=target.exists()
                    if exists:
                        require(act=='resume' and (target/'weights/last.pt').is_file(),
                                f"{target} 已存在，未覆盖。若训练中断且有 last.pt，请用 resume.sh")
                    step='resume' if exists else 'train'
                else:step=act
                if k in MONO:mono_job(step,p,c,gpu,where,i)
                elif step in ('train','resume') and c['model']['local_input']==640:
                    extra=['--resume',target/'weights/last.pt'] if step=='resume' else []
                    call(['train.py','--cfg',p,'--device',gpu,*extra])
                else:call([C/'suite.py','worker',step,g,i,gpu,where])
                if act in ('train','resume'):
                    require(finished(k,c),f'{i} 退出后未检测到完整训练记录和 best.pt')
    if testing:collect(where)
    print('[完成]',GROUPS[g],act,flush=True)

GUIDE="""# UAV-CB 论文实验

本套脚本从安装时读取的 27_AOPF_EQ640_Full_seed42_best.yaml 生成，保留本机四个 Sigma 的实际值。manifest.json 记录源文件哈希。脚本不会更改 v7 的公共源码、原配置及 runs/aopf。H4 是原目录的物理副本，内部的历史 config.json、原评估结果和权重保留当时的内容。新测试单独存储。

在 v7 根目录激活 tcy 后执行。单卡训练默认 GPU 7，验证和测试默认 GPU 0。GPU 变量覆盖默认值，使用环境可见的编号。每组目录内均有以下脚本。

- bash check.sh 检查配置及单模态计划，并在整图 1280 和 1920 读取三个划分各一个样本。
- bash train.sh 前台依序训练，已完成则复用。遇到不完整的同名目录立即停止。
- bash resume.sh 续训有 last.pt 的实验，然后继续后续任务。续训不能保证恢复所有 RNG 状态。
- bash val.sh 和 bash test.sh 分别评估验证集和测试集。默认检查整组已经完成才开始，诊断和降质条件无需再训练。组 07 的单独测试也需要 M3。
- bash start.sh all 在后台依次训练和测试，默认 TRAIN_GPU=7、TEST_GPU=0，任一步失败将停止。第 07 组选择部分 ID 训练时也会检查或补训作为分组参照的 M3。
- bash start.sh train 或 bash start.sh test 通过 nohup 启动，自动保存日志及 PID。每个脚本都可在末尾追加本组指定 ID，例如 bash start.sh train M0 M2。同一 GPU 上本套脚本按锁串行，不检查外部 GPU 进程。等训练结束再提交对应的测试。
- 各组评估写到 runs/UAV-CB/组名/evaluation/划分/时间戳/results.csv。单模态使用 mono_yolo_baseline 原生评估器，保留 baseline_metrics.json，FPS 计时口径与双模态不同。双模态调用参考后端，不用 SON Lean。G03 的大图测试 batch 1，常规双模态 batch 4。跨设置 FPS 请按同一 batch 另测。
- 目录中的 sources.json 指向各实验的实际权重目录。共享实验只训练一次。每个 YAML 都有可单独运行的命令，整图高分辨率请通过这里的脚本执行，以启用独立进程内的尺寸设置。

## 02_Overall
M0 整图 Add、M1 Only ACRI 掩码 Add、M2 Only AOPF、M3 Full。M0/M2 的实际输入均为 640。M3 按指定配置重新训练，不自动挑选或导入最高分旧权重。

## 03_Resolution
H1 / H1b / H2 为 RGB 单模态 640 / 1280 / 1920，走 mono_yolo_baseline，物理 batch 为 16 / 4 / 2，nbs=32。H3 / H3b / H4 为整图双模态 Add 640 / 1280 / 1920。H3b 的 batch 2、累积 16，H4 使用原设置，TIR 在大图模式下插值并填充。同等名义 batch 不等同于相同 BN 统计。单模态与双模态的训练器和评估器不同，单模态只作尺度参考。
H5 固定 RGB 窗口 640 和普通 Top-2，H6 自适应窗口和普通 Top-2，H7 自适应窗口和互补 Top-2。三组均用掩码 Add，保留学习式候选。H8 为完整模型。H3/H7/H8 复用 M0/M1/M3。
H7、H8 额外对有效 RGB 高分支做长边降至 640、1280 后再恢复的诊断，语义输入、TIR、采样几何不变。与原始 1920 分支比较。该操作是对已有权重的细节敏感性测试，与重新训练整图 RGB 1280 不同。

## 04_ACRI
R1 固定大小普通 Top-2，R2 无 CMI，R3 固定 RGB 大小，R4 去掉不确定性边界扩展，R5 普通 Top-2，R6 关闭 GT 辅助选区，均保留 AOPF。用 R1/R3/R5/M3 分析自适应尺度和互补选择的交互。R4 保留相应监督。

## 05_AOPF
F1 去掉原生采样信息，F2 去掉内容路由，F3 去掉匹配证据，另含 M1 和 M3 对照。M3 在测试或验证时附加无元数据、打乱元数据、仅同层、有效尺度均匀路由、局部 RGB、打乱局部 TIR、resize_add 七项推理诊断。这些推理干预不作为独立重训结果。

## 07_CrossResolution
训练脚本检查或补训 M1、F1、M3。测试先对无增强训练集使用固定 M3，按第一对 ROI 的 |log2 ρ| 取 1/3 与 2/3 分位点，ρ 为横纵名义采样比的几何平均。把同一测试分组应用到三模型，保留每图两个视图，按整图统计。空组留空，分组记录在 sampling_groups.json。分组指标使用无额外退化的数据。
三模型另测原始 TIR 和有效内容长边 320 / 160 两档。UAV-CB 的 640×512 对应 320×256、160×128。只处理有效区，恢复原画布后输入网络，几何信息和原标签不变，退化同时作用于 ACRI 和局部融合。它测量未知退化鲁棒性，不向网络泄漏缩放倍率。此组不计时，避免混入额外干预的开销。
"""

def main():
    sys.path.insert(0,str(Path.cwd()))
    a=sys.argv[1:]
    if a and a[0]=='run':
        require(a[1] in GROUPS and a[2] in ('train','resume','test','val','check'),'参数错误')
        execute(a[1],a[2],a[3:])
    elif a and a[0]=='worker':worker(*a[1:])
    elif a and a[0]=='cross':cross(a[1],a[2],Path(a[3]),a[4:])
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument('--dry-run',action='store_true')
        p.add_argument('--root',type=Path,default=Path.cwd())
        args=p.parse_args()
        os.chdir(args.root)
        install(args.dry_run)
if __name__=='__main__':main()
