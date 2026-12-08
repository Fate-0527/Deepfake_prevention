# -*- coding: utf-8 -*-
"""첨부 지원 메일 알림.  사용: notify_mail_attach.py <제목> <본문파일|-> [첨부...]

notify_mail.py 와 같은 자격증명(~/.config/exp256_smtp.json)을 쓴다. 기존 파일은 건드리지 않는다.
첨부 총량이 20MB 를 넘으면 큰 것부터 떨어뜨리고 본문에 그 사실을 적는다.
"""
import os, sys, json, smtplib, ssl, socket, time, mimetypes
from email.message import EmailMessage

CFG = os.path.expanduser("~/.config/exp256_smtp.json")
LIMIT = 20 * 1024 * 1024

def send(subject, body, paths):
    if not os.path.exists(CFG):
        print(f"[notify] 자격증명 없음: {CFG} — 메일 건너뜀", flush=True); return False
    c = json.load(open(CFG))
    files = [p for p in paths if os.path.isfile(p)]
    files.sort(key=os.path.getsize)
    keep, total, dropped = [], 0, []
    for p in files:
        s = os.path.getsize(p)
        if total + s <= LIMIT: keep.append(p); total += s
        else: dropped.append((p, s))
    if dropped:
        body += "\n\n[첨부 용량 초과로 제외]\n" + "\n".join(
            f"  {os.path.basename(p)}  {s/1e6:.1f}MB  → 서버 경로 {p}" for p, s in dropped)
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        body += "\n\n[첨부 파일 없음]\n" + "\n".join(f"  {p}" for p in missing)

    m = EmailMessage()
    m["Subject"] = subject; m["From"] = c["user"]; m["To"] = c["to"]
    m.set_content(body[:200000])
    for p in keep:
        ctype, _ = mimetypes.guess_type(p)
        maj, _, sub = (ctype or "application/octet-stream").partition("/")
        with open(p, "rb") as f:
            m.add_attachment(f.read(), maintype=maj, subtype=sub, filename=os.path.basename(p))
    port = int(c.get("port", 465))
    for attempt in range(1, 4):
        try:
            if port == 465:
                with smtplib.SMTP_SSL(c["host"], port, context=ssl.create_default_context(), timeout=120) as s:
                    s.login(c["user"], c["password"]); s.send_message(m)
            else:
                with smtplib.SMTP(c["host"], port, timeout=120) as s:
                    s.starttls(context=ssl.create_default_context())
                    s.login(c["user"], c["password"]); s.send_message(m)
            print(f"[notify] 발송 완료 -> {c['to']}  첨부 {len(keep)}개 {total/1e6:.1f}MB", flush=True)
            return True
        except (smtplib.SMTPException, socket.error, ssl.SSLError) as e:
            print(f"[notify] 시도 {attempt} 실패: {type(e).__name__}: {e}", flush=True)
            if attempt < 3: time.sleep(20)
    return False

if __name__ == "__main__":
    subj = sys.argv[1] if len(sys.argv) > 1 else "exp256 알림"
    src  = sys.argv[2] if len(sys.argv) > 2 else "-"
    body = sys.stdin.read() if src == "-" else open(src, errors="ignore").read()
    sys.exit(0 if send(subj, body, sys.argv[3:]) else 1)
