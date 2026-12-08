import os, shutil
E="/data2/deepfake/exp256"; ds="taucmpA"; i="img00000002"
CELLS=[("TD_T065",f"{E}/runs/eot_ablate/out/main/B_k4m25"),
       ("TD_A_V50",f"{E}/runs/tau_deep_256/out/main/A_V50"),
       ("TD_B_V35",f"{E}/runs/tau_deep_256/out/main/B_V35"),
       ("TD_C_V20",f"{E}/runs/tau_deep_256/out/main/C_V20"),
       ("TD_D_I35",f"{E}/runs/tau_deep_256/out/main/D_I35"),
       ("TD_E_V35I35",f"{E}/runs/tau_deep_256/out/main/E_V35I35"),
       ("TD_F_V20I20",f"{E}/runs/tau_deep_256/out/main/F_V20I20")]
CELLS+=[(f"TI_{t}",f"{E}/runs/tau_id_070/out/main/{t}") for t in
        ("V065_I065","V070_I070","V070_I050","V070_I035","V070_I020","V070_I000","V070_Im020")]
for d in (f"{E}/src256/{ds}",f"{E}/prot/{ds}",f"{E}/swaps/{ds}"): shutil.rmtree(d,ignore_errors=True)
open(f"{E}/ids_{ds}.txt","w").write(i+"\n")
os.makedirs(f"{E}/src256/{ds}",exist_ok=True)
os.symlink(f"{E}/src256/celeba/{i}.png", f"{E}/src256/{ds}/{i}.png")
n=0
for tag,d in CELLS:
    s=f"{d}/{i}.png"
    if not os.path.exists(s): print("누락",tag); continue
    os.makedirs(f"{E}/prot/{ds}/{tag}",exist_ok=True)
    os.symlink(os.path.realpath(s), f"{E}/prot/{ds}/{tag}/{i}.png"); n+=1
print(f"[{ds}] 보호본 {n}칸")
