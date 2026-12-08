# -*- coding: utf-8 -*-
"""실험 가드 — 설정이 어긋나면 **조용히 진행하지 말고 에러를 낸다**, 그리고 메일로 보낸다.

이 모듈이 존재하는 이유(2026-09-07 실제 사고 6건):
  1. ID_MODE/MERGE 를 받아놓고 파싱하지 않음 → 백본이 파일 존재 여부로만 결정됐다
  2. glint360k 경로가 없는데 경고 한 줄 찍고 2-백본으로 계속 돌았다
  3. 공격 실패 시 clean 이미지를 그대로 저장 → 파일 개수는 200/200 으로 보였다
  4. attack_ensemble.py 가 머신마다 내용이 달랐다
  5. 같은 가중치 파일인데 전처리가 달라 다른 손실항이 됐다
  6. det_thresh 가 못 잡으면 조용히 빈 결과를 냈다

공통점: **에러를 내야 할 자리에서 계속 진행했다.** 그래서 로그는 정상으로 보이고
메타데이터에는 의도한 설정이 찍히며, 틀린 것은 출력물을 뜯어봐야만 드러났다.

사용:
    from expguard import guard, require_file, require_env, verify_attack_output, ExpConfigError

    @guard("G4 정본 공격")                       # 예외 → 메일 발송 → 재raise
    def main():
        require_env("ID_MODE", allowed={"irse"})
        irse = require_file(os.environ["IRSE_CKPT"], "IRSE-101",
                            md5="b336459adfcf9541a7f762ea46962479")
        ...
        verify_attack_output(out_dir, expect_n=100, expect_terms={"irse"}, eps=8/255)
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import ssl
import sys
import traceback
from typing import Iterable, Optional

CRED_PATH = os.path.expanduser("~/.claude_notify_creds")


class ExpConfigError(RuntimeError):
    """설정/전제 위반. 경고가 아니라 중단 사유다."""


# --------------------------------------------------------------------------- #
# 메일
# --------------------------------------------------------------------------- #
def _load_creds() -> Optional[dict]:
    if not os.path.exists(CRED_PATH):
        return None
    cfg = {}
    with open(CRED_PATH) as f:
        for line in f:
            if "=" in line:
                k, v = line.strip().split("=", 1)
                cfg[k] = v
    return cfg if {"SMTP_USER", "SMTP_PASS", "SMTP_TO"} <= cfg.keys() else None


def notify_error(subject: str, body: str) -> bool:
    """에러 메일 발송. 발송 실패가 원래 예외를 가리지 않도록 예외를 삼키고 bool 반환."""
    host = socket.gethostname()
    subject = f"[DeepFake:{host}] {subject}"
    cfg = _load_creds()
    if cfg is None:
        # 자격증명이 없는 머신(예: Blackwell)에서는 마커 파일로 남긴다.
        marker = os.path.expanduser("~/EXPERIMENT_ERROR.txt")
        try:
            with open(marker, "a") as f:
                f.write(f"\n===== {subject} =====\n{body}\n")
            print(f"[expguard] 메일 자격증명 없음 → {marker} 에 기록", file=sys.stderr, flush=True)
        except Exception:
            pass
        return False
    try:
        import smtplib
        from email.message import EmailMessage

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = cfg["SMTP_USER"]
        msg["To"] = cfg["SMTP_TO"]
        msg.set_content(body)
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=30) as s:
            s.login(cfg["SMTP_USER"], cfg["SMTP_PASS"])
            s.send_message(msg)
        print(f"[expguard] 에러 메일 발송 → {cfg['SMTP_TO']}", file=sys.stderr, flush=True)
        return True
    except Exception as e:  # 메일 실패로 원 예외를 잃지 않는다
        print(f"[expguard] 메일 발송 실패: {e!r}", file=sys.stderr, flush=True)
        return False


def guard(label: str):
    """데코레이터. 예외가 나면 전체 트레이스백을 메일로 보내고 그대로 다시 raise 한다."""
    def deco(fn):
        def wrapper(*a, **kw):
            try:
                return fn(*a, **kw)
            except BaseException as e:
                body = (
                    f"작업: {label}\n"
                    f"호스트: {socket.gethostname()}\n"
                    f"cwd: {os.getcwd()}\n"
                    f"명령: {' '.join(sys.argv)}\n"
                    f"예외: {type(e).__name__}: {e}\n\n"
                    f"{traceback.format_exc()}"
                )
                notify_error(f"{label} 실패", body)
                raise
        wrapper.__name__ = getattr(fn, "__name__", "wrapped")
        return wrapper
    return deco


# --------------------------------------------------------------------------- #
# 프리플라이트 — 없으면 에러
# --------------------------------------------------------------------------- #
def md5(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def require_file(path: str, label: str, expect_md5: Optional[str] = None) -> str:
    """파일이 없으면 **경고가 아니라 에러**. 사고 #2 방지."""
    if not path:
        raise ExpConfigError(f"{label}: 경로가 비어 있음")
    if not os.path.exists(path):
        raise ExpConfigError(f"{label}: 파일 없음 → {path}\n"
                             f"  (이전에는 여기서 경고만 찍고 해당 항 없이 계속 돌았다)")
    if expect_md5:
        got = md5(path)
        if got != expect_md5:
            raise ExpConfigError(f"{label}: md5 불일치 → {path}\n  기대 {expect_md5}\n  실제 {got}")
    return path


def require_env(name: str, allowed: Optional[Iterable[str]] = None) -> str:
    """환경변수가 없거나 허용값 밖이면 에러. 사고 #1 방지."""
    v = os.environ.get(name)
    if v is None:
        raise ExpConfigError(f"환경변수 {name} 미설정")
    if allowed is not None and v not in set(allowed):
        raise ExpConfigError(f"환경변수 {name}={v!r} 는 허용값 {sorted(set(allowed))} 밖")
    return v


def require_same_content(paths: dict[str, str]) -> str:
    """여러 경로의 내용이 같은지 확인. 사고 #4(머신별 파일 상이) 방지.
    paths = {'라벨': '경로'} — 하나라도 다르면 에러."""
    seen = {}
    for label, p in paths.items():
        require_file(p, label)
        seen[label] = md5(p)
    uniq = set(seen.values())
    if len(uniq) > 1:
        detail = "\n".join(f"  {k}: {v}  ({paths[k]})" for k, v in seen.items())
        raise ExpConfigError(f"같은 역할의 파일 내용이 서로 다름:\n{detail}")
    return next(iter(uniq))


def announce(**kv) -> None:
    """실제로 적용된 설정을 한 줄씩 남긴다. 의도가 아니라 실현값을 적을 것."""
    print("[expguard] 실현 설정:", flush=True)
    for k, v in kv.items():
        print(f"    {k} = {v}", flush=True)


# --------------------------------------------------------------------------- #
# 포스트플라이트 — 산출물이 진짜인지
# --------------------------------------------------------------------------- #
def verify_attack_output(
    out_dir: str,
    expect_n: int,
    expect_terms: Optional[set] = None,
    eps: Optional[float] = None,
    terms_key: str = "id_details",
    allow_fallback: bool = True,
    legacy_id_mode_map: Optional[dict] = None,
) -> dict:
    """공격 산출물 검증. **파일 개수가 아니라 내용으로** 센다. 사고 #3·#5·#6 방지.

    - 무섭동(L2==0) 산출물이 하나라도 있으면 에러
    - 실제 손실항 구성이 expect_terms 와 다르면 에러
    - eps 를 주면 Linf <= eps*255 위반 시 에러

    항 구성 판정 우선순위: json['id_details'] > json['merged_terms'] > legacy_id_mode_map[id_mode].
    셋 다 없으면 **유추하지 않고 에러**를 낸다 — 유추가 바로 이번 사고의 원인이었다.
    """
    if not os.path.isdir(out_dir):
        raise ExpConfigError(f"산출 디렉터리 없음: {out_dir}")
    js = sorted(f for f in os.listdir(out_dir) if f.endswith(".json"))
    if len(js) != expect_n:
        raise ExpConfigError(f"산출 json {len(js)}개, 기대 {expect_n}개 → {out_dir}")

    blank, bad_terms, over_eps, modes = [], [], [], {}
    for f in js:
        j = json.load(open(os.path.join(out_dir, f)))
        sid = j.get("sid") or j.get("src") or f[:-5]

        l2 = j.get("L2")
        if l2 is not None and float(l2) == 0.0:
            blank.append(sid)                      # 공격이 clean 을 그대로 저장한 경우

        m = j.get("mode") or ("strict" if j.get("success") else "unknown")
        modes[m] = modes.get(m, 0) + 1

        if expect_terms is not None:
            det = j.get(terms_key)
            if isinstance(det, dict):
                got = {k for k, v in det.items() if v is not None}
            elif isinstance(j.get("merged_terms"), list):
                got = set(j["merged_terms"])
            elif legacy_id_mode_map is not None:
                # 구형 스키마는 "로드된 항"만 기록하고 "병합된 항"은 기록하지 않는다.
                # s_* 가 non-null 이어도 손실에 들어갔다는 뜻이 아니다(로그 전용일 수 있음).
                # 그래서 유추하지 않고, 호출자가 명시한 매핑으로만 판정한다.
                im = j.get("id_mode")
                if im not in legacy_id_mode_map:
                    raise ExpConfigError(
                        f"{sid}: id_mode={im!r} 가 legacy_id_mode_map 에 없음. "
                        f"이 스키마는 병합 항을 기록하지 않으므로 유추할 수 없다.")
                got = set(legacy_id_mode_map[im])
            else:
                raise ExpConfigError(
                    f"{sid}: json 에 '{terms_key}' 도 'merged_terms' 도 없다. "
                    f"이 스키마는 **어떤 항이 실제로 손실에 들어갔는지 기록하지 않는다** — "
                    f"s_* 가 non-null 이어도 로그 전용일 수 있다(2026-09-07 사고 #1). "
                    f"러너가 merged_terms 를 기록하도록 고치거나 legacy_id_mode_map 을 넘길 것.")
            if got != set(expect_terms):
                bad_terms.append((sid, sorted(got)))

        if eps is not None:
            li = j.get("Linf")
            if li is not None and float(li) > eps * 255.0 + 0.5:
                over_eps.append((sid, float(li)))

    problems = []
    if blank:
        problems.append(f"무섭동 산출물 {len(blank)}장 (L2=0): {blank[:5]}"
                        f"{' …' if len(blank) > 5 else ''}\n"
                        f"    → 공격이 실패하고 clean 을 그대로 저장한 것. 파일은 정상으로 보인다.")
    if bad_terms:
        problems.append(f"손실항 구성 불일치 {len(bad_terms)}장, 기대 {sorted(expect_terms)}: "
                        f"{bad_terms[:3]}{' …' if len(bad_terms) > 3 else ''}")
    if over_eps:
        problems.append(f"eps 경계 초과 {len(over_eps)}장 (한계 {eps*255:.1f}/255): {over_eps[:3]}")
    if not allow_fallback and modes.get("strict", 0) != expect_n:
        problems.append(f"strict 성공이 {modes.get('strict',0)}/{expect_n}")

    if problems:
        raise ExpConfigError(f"산출물 검증 실패 ({out_dir}):\n  - " + "\n  - ".join(problems))

    summary = {"n": len(js), "modes": modes}
    print(f"[expguard] 산출물 검증 통과: {summary}", flush=True)
    return summary


if __name__ == "__main__":
    # 자체 점검: 존재하지 않는 경로가 에러를 내는지
    try:
        require_file("/nonexistent/x.tar", "테스트")
    except ExpConfigError as e:
        print("OK — 없는 파일이 에러를 냄:", str(e).splitlines()[0])
    try:
        os.environ.pop("__NOPE__", None)
        require_env("__NOPE__")
    except ExpConfigError as e:
        print("OK — 없는 환경변수가 에러를 냄:", e)
    print("expguard self-check done")
