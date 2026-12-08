# -*- coding: utf-8 -*-
"""1024 tau 격자의 보호본을 Blackwell 에서 스왑한다. 이미 있는 건 건너뛴다.
   사용: grid_swaps.py            (가능한 칸 전부)
         grid_swaps.py TAG TAG... (특정 칸만)
"""
import os, sys, csv, json, subprocess, shutil, time
E="/data2/deepfake/exp256"
SRC1024="/data2/deepfake/face_swap_dataset/source_celeba"
TGT1024="/data2/deepfake/face_swap_dataset/target_celeba"
SW=f"{E}/runs/tau_grid_1024/swaps"
BW="deepfake@BLACKWELL_HOST"; PORT="2222"
RW="/tmp/gridswap"
PYB="/home/deepfake/Proactive_Defense/envs/protect_image/bin/python"

CELLS={  # tag -> (출력경로, tau_vae, tau_id)
 "V065":(f"{E}/runs/tau_vae_1024/out/main/V065",0.65,0.65),
 "V050":(f"{E}/runs/tau_vae_1024/out/main/V050",0.50,0.65),
 "V035":(f"{E}/runs/tau_vae_1024/out/main/V035",0.35,0.65),
 "V020":(f"{E}/runs/tau_vae_1024/out/main/V020",0.20,0.65),
 "H_V65I15":(f"{E}/runs/tau_id_1024/out/main/H_V65I15",0.65,0.15),
 "J_V20I15":(f"{E}/runs/tau_id_1024/out/main/J_V20I15",0.20,0.15),
}
for t,tv,ti in (("G_V65I40",0.65,0.40),("G_V20I40",0.20,0.40),("G_V35I15",0.35,0.15),
                ("G_V50I15",0.50,0.15),("G_V35I40",0.35,0.40),("G_V50I40",0.50,0.40)):
    CELLS[t]=(f"{E}/runs/tau_grid_1024/out/main/{t}",tv,ti)

IDS=[l.strip() for l in open(f"{E}/runs/tau_grid_1024/ids_main.txt") if l.strip()]
TGT={r[0]:os.path.basename(r[2]) for r in list(csv.reader(open(f"{E}/csv/clean_celeba.csv")))[1:]}
MODELS=("qwen2511","klein9b")

def sh(c,**k): return subprocess.run(c,shell=True,capture_output=True,text=True,**k)

want=sys.argv[1:] or list(CELLS)
todo=[]   # (tag, sid, srcpath)
for tag in want:
    if tag not in CELLS: print(f"[skip] 모르는 칸 {tag}"); continue
    d=CELLS[tag][0]
    for i in IDS:
        p=f"{d}/{i}.png"
        if not os.path.exists(p): continue
        if all(os.path.exists(f"{SW}/{m}/{tag}/{i}.png") for m in MODELS): continue
        todo.append((tag,i,p))
# clean 기준선
for i in IDS:
    if all(os.path.exists(f"{SW}/{m}/clean/{i}.png") for m in MODELS): continue
    todo.append(("clean",i,f"{SRC1024}/{i}.png"))

if not todo:
    print("[swaps] 할 일 없음"); sys.exit(0)
print(f"[swaps] {len(todo)}쌍  (칸 {len(set(t for t,_,_ in todo))}개)")

stage="/tmp/claude-1001/-data2-deepfake-DeepFake-Prevention-Prevention/33a2a2ec-778b-4ee7-880a-81f50e1f551c/scratchpad/gridswap"
shutil.rmtree(stage,ignore_errors=True); os.makedirs(f"{stage}/src",exist_ok=True)
rows=[("pair_id","source","target")]
for tag,i,p in todo:
    shutil.copy(p,f"{stage}/src/{i}__{tag}.png")
    tp=f"{TGT1024}/{TGT[i]}"
    if not os.path.exists(tp): print(f"[warn] 타깃 없음 {tp}"); continue
    if not os.path.exists(f"{stage}/src/{i}__tgt.png"): shutil.copy(tp,f"{stage}/src/{i}__tgt.png")
    rows.append((f"{i}__{tag}",f"{RW}/src/{i}__{tag}.png",f"{RW}/src/{i}__tgt.png"))
with open(f"{stage}/pairs.csv","w",newline="") as f: csv.writer(f).writerows(rows)

sh(f"ssh -n -p {PORT} {BW} 'rm -rf {RW} && mkdir -p {RW}/src {RW}/out'")
sh(f"rsync -a -e 'ssh -p {PORT}' {stage}/src/ {BW}:{RW}/src/")
sh(f"scp -P {PORT} -q {stage}/pairs.csv {BW}:{RW}/pairs.csv")

cmd=(f'cd /tmp && setsid nohup bash -c "'
     f'export PAIRS_CSV={RW}/pairs.csv CUDA_VISIBLE_DEVICES=0; '
     f'mkdir -p {RW}/out/qwen2511 {RW}/out/klein9b; '
     f'echo START \\$(date +%H:%M:%S); '
     f'QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors '
     f'OUT={RW}/out/qwen2511 {PYB} /tmp/qwen_batch_lora_pair.py; '
     f'KLEIN_SIZE=9b OUT={RW}/out/klein9b {PYB} /tmp/klein_swap_pair.py; '
     f'echo ALL_DONE \\$(date +%H:%M:%S)" </dev/null > {RW}/swap.log 2>&1 & exit 0')
sh(f"timeout 25 ssh -n -p {PORT} {BW} '{cmd}'")
print("[swaps] 원격 시작")

n=len(rows)-1
for k in range(400):
    r=sh(f"ssh -n -p {PORT} {BW} 'grep -c ALL_DONE {RW}/swap.log 2>/dev/null; "
         f"ls {RW}/out/qwen2511/*.png 2>/dev/null|wc -l; ls {RW}/out/klein9b/*.png 2>/dev/null|wc -l'")
    v=[x.strip() for x in r.stdout.split()]
    done = v and v[0]=="1"
    print(f"[swaps] {time.strftime('%H:%M')} qwen {v[1] if len(v)>1 else '?'}/{n}  klein {v[2] if len(v)>2 else '?'}/{n}",flush=True)
    if done: break
    time.sleep(120)

for m in MODELS:
    os.makedirs(f"{SW}/{m}",exist_ok=True)
sh(f"rsync -a -e 'ssh -p {PORT}' {BW}:{RW}/out/ {stage}/out/")
moved=0
for m in MODELS:
    d=f"{stage}/out/{m}"
    if not os.path.isdir(d): continue
    for fn in os.listdir(d):
        if not fn.endswith(".png"): continue
        sid,_,tag=fn[:-4].partition("__")
        os.makedirs(f"{SW}/{m}/{tag}",exist_ok=True)
        shutil.copy(f"{d}/{fn}",f"{SW}/{m}/{tag}/{sid}.png"); moved+=1
print(f"[swaps] 회수·정리 {moved}장 -> {SW}")
