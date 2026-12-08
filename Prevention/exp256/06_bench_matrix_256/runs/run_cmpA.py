import sys, importlib.util
E="/data2/deepfake/exp256"; DS="taucmpA"
TD=[("TD_T065","[심화] 0.65/0.65"),("TD_A_V50","[심화] 0.50/0.65"),("TD_B_V35","[심화] 0.35/0.65"),
    ("TD_C_V20","[심화] 0.20/0.65"),("TD_D_I35","[심화] 0.65/0.35"),("TD_E_V35I35","[심화] 0.35/0.35"),
    ("TD_F_V20I20","[심화] 0.20/0.20")]
TI=[("TI_V065_I065","[ID] 0.65/0.65"),("TI_V070_I070","[ID] 0.70/0.70"),("TI_V070_I050","[ID] 0.70/0.50"),
    ("TI_V070_I035","[ID] 0.70/0.35"),("TI_V070_I020","[ID] 0.70/0.20"),("TI_V070_I000","[ID] 0.70/0.00"),
    ("TI_V070_Im020","[ID] 0.70/-0.20")]
sys.argv=["score_all.py",DS,"--no-fid"]
spec=importlib.util.spec_from_file_location("score_all",f"{E}/score_all.py")
sa=importlib.util.module_from_spec(spec); spec.loader.exec_module(sa)
sa.CONDS=[c for c,_ in TD+TI]; sa.NAME={c:n for c,n in TD+TI}
print(f"### 보호본 비용만 정확 비교 — 같은 장(img00000002), 같은 원본. score_all.py 표 A")
sa.table_A()
