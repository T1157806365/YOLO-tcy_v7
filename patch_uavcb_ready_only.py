#!/usr/bin/env python3
"""Patch installed UAVCB_Paper suite to evaluate finished experiments only."""
import argparse
import datetime
import os
from pathlib import Path
import shutil
import tempfile

TARGET = Path('configs/experiments/UAVCB_Paper/suite.py')
MARKER = '# UAVCB_READY_ONLY_V1'
HELPER = '''# UAVCB_READY_ONLY_V1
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


'''
CHECK = '''        if testing:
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
'''
def edit(src):
    if MARKER in src:
        if HELPER not in src or CHECK not in src:raise ValueError('发现不同版本的补丁，保留原文件')
        return src
    def sub(old,new):
        nonlocal src
        if src.count(old)!=1:raise ValueError(f'原文件结构不一致，未写入。检查 {old[:65]}')
        src=src.replace(old,new,1)
    sub('def execute(g,act,ids):',HELPER+'def execute(g,act,ids):')
    sub('    refs={}\n','    refs={}\n    skipped={}\n')
    anchor=next((line for line in src.splitlines() if line.startswith('        if testing:require(finished(k,c),')),None)
    if not anchor:raise ValueError('找不到原来的整组检查，未修改')
    sub('        refs[i]=str(target)\n'+anchor+'\n',CHECK)
    sub("    if testing:save(where/'checkpoints.json',refs)\n","")
    # Group 07: natural gap bins require the same M3 reference. TIR downsampling does not.
    x=src.index("    cfg=checked_config(cfgfile('07','M3'))",src.index('def cross('))
    y=src.index('    for i in ids:',x)
    old=src[x:y]
    if 'grouped=cut_groups(' not in old:raise ValueError('第7组代码已改变，未修改')
    sub(old,"    grouped={}\n    if 'M3' in json.loads((folder/'checkpoints.json').read_text()):\n"+
        ''.join('    '+line for line in old.splitlines(keepends=True))+
        "    else:\n        print('[跳过] M3 未就绪，保留 TIR 退化测试，暂不做采样差异分组',flush=True)\n")
    sub("require(len(index)==len(ds) and index.keys()==other.keys(),",
        "require(len(index)==len(ds) and (not grouped or index.keys()==other.keys()),")
    compile(src,str(TARGET),'exec')
    return src

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--restore',type=Path,metavar='BACKUP')
    a=p.parse_args()
    root=a.root.resolve()
    f=root/TARGET
    if not f.is_file() or f.is_symlink():p.error(f'请在 v7 根目录运行，找不到 {f}')
    raw=f.read_bytes()
    def changed(data):
        s=data.decode('utf-8')
        crlf='\r\n' in s
        s=edit(s.replace('\r\n','\n'))
        return (s.replace('\n','\r\n') if crlf else s).encode('utf-8')
    if a.restore:
        new=a.restore.read_bytes()
        if MARKER.encode() in new or changed(new)!=raw:p.error('备份与当前文件不匹配，未覆盖')
    else:new=changed(raw)
    if new==raw:
        print('[已安装] 无需重复修改');return
    if a.dry_run:
        print('[预检通过] 仅修改',f);return
    backup=root/'backups'/('UAVCB_ready_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))/'suite.py'
    backup.parent.mkdir(parents=True,exist_ok=False)
    shutil.copy2(f,backup)
    with tempfile.TemporaryDirectory(dir=f.parent) as d:
        tmp=Path(d)/'suite.py'
        tmp.write_bytes(new)
        shutil.copymode(f,tmp)
        if backup.read_bytes()!=raw or f.read_bytes()!=raw:raise RuntimeError('文件发生变化，未写入')
        os.replace(tmp,f)
    print('[已恢复]' if a.restore else '[已安装]',f)
    print('[备份]',backup)
if __name__=='__main__':main()
