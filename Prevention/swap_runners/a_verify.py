# -*- coding: utf-8 -*-
"""A(E_IRSE) 최종 검증 + 결과 메일. 성공/실패 모두 통지."""
import sys, json, glob, statistics
sys.path.insert(0, '/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners')
from expguard import verify_attack_output, notify_error, ExpConfigError
D = '/data2/deepfake/rerun/E_IRSE'
try:
    verify_attack_output(D, expect_n=20, expect_terms={'irse'},
                         legacy_id_mode_map={'irse': {'irse'}})
    d = [json.load(open(p)) for p in glob.glob(D + '/*.json')]
    mean = lambda k: statistics.mean(x[k] for x in d if x.get(k) is not None)
    body = (
        "A(인코더 절제 E_IRSE) 완료 — 20/20 검증 통과. 지시대로 여기서 멈춥니다.\n\n"
        "  손실항: IRSE-101 단독 (glintr100 병합 제외)\n"
        f"  s_irse 평균 {mean('s_irse'):+.3f}   (공격 대상)\n"
        f"  s_arc  평균 {mean('s_arc'):+.3f}   (미공격이므로 높아야 정상)\n"
        f"  L2     평균 {mean('L2'):.1f}      (E_G360 47.4 / E_R50 47.8 과 같은 대역이어야 비교 가능)\n"
        f"  성공 {sum(1 for x in d if x.get('success'))}/20\n\n"
        "다음 단계(미실행): 이 20장으로 7모델 스왑 → 채점 → T6 절제표 → 인코더 확정.\n"
        "B(정본 bounded CW)는 중지 상태. celebahq 39장 보존되어 있어 재개 시 이어받습니다."
    )
    print(body, flush=True)
    notify_error("A 완료 — 검증 통과", body)
except ExpConfigError as e:
    print(e, flush=True)
    notify_error("A 완료 — 검증 실패", str(e))
