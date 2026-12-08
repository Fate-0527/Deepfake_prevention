# -*- coding: utf-8 -*-
"""score_all.py 를 원본 그대로 import 해 CONDS/NAME/MODELS 만 주입해 돌린다.
사용: run_score_all_tau.py <taudeep256|tauid070>"""
import sys, os, importlib.util, time
E="/data2/deepfake/exp256"
DS=sys.argv[1]
SPEC={
 "taudeep256": dict(models=["qwen2511","klein9b"],
   conds=[("T065","tau 0.65/0.65"),("A_V50","A 0.50/0.65"),("B_V35","B 0.35/0.65"),
          ("C_V20","C 0.20/0.65"),("D_I35","D 0.65/0.35"),("E_V35I35","E 0.35/0.35"),
          ("F_V20I20","F 0.20/0.20")]),
 "tauid070": dict(models=["qwen2509","qwen2511","klein4b","klein9b"],
   conds=[("V065_I065","0.65/0.65 대조"),("V070_I070","0.70/0.70"),("V070_I050","0.70/0.50"),
          ("V070_I035","0.70/0.35"),("V070_I020","0.70/0.20"),("V070_I000","0.70/0.00"),
          ("V070_Im020","0.70/-0.20")]),
}[DS]
# score_all.py 는 import 시점에 sys.argv 로 DS 를 읽는다
sys.argv=["score_all.py", DS, "--no-fid"]
spec=importlib.util.spec_from_file_location("score_all", f"{E}/score_all.py")
sa=importlib.util.module_from_spec(spec); spec.loader.exec_module(sa)
sa.MODELS=SPEC["models"]
sa.CONDS=[c for c,_ in SPEC["conds"]]
sa.NAME={c:n for c,n in SPEC["conds"]}
t0=time.time()
print(f"### score_all.py  DS={DS}  모델 {sa.MODELS}  조건 {len(sa.CONDS)}개  표본 {len(sa.ids)}장")
print("### 표 E(생성 시간)는 드라이버 로그 형식이 달라 생략. FID 는 표본이 작아 끔.")
sa.table_A(); sa.table_B(); sa.table_CD()
print(f"\nSCORE_ALL_DONE {DS} ({(time.time()-t0)/60:.1f}분)")
