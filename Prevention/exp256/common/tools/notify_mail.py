# -*- coding: utf-8 -*-
"""실험 완료 메일 알림.   사용: notify_mail.py <제목> <본문파일 또는 ->

자격증명은 ~/.config/exp256_smtp.json 에서 읽는다(대화나 코드에 남기지 않음):
    {"host":"smtp.gmail.com","port":465,"user":"<보내는주소>","password":"<앱 비밀번호>","to":"<받는주소>"}

Gmail 은 계정 비밀번호가 아니라 **앱 비밀번호**(16자)가 필요하다.
2단계 인증을 켠 뒤 https://myaccount.google.com/apppasswords 에서 발급한다.
"""
import os, sys, json, smtplib, ssl, socket, time
from email.message import EmailMessage

CFG = os.path.expanduser("~/.config/exp256_smtp.json")

def send(subject, body):
    if not os.path.exists(CFG):
        print(f"[notify] 자격증명 없음: {CFG} — 메일 건너뜀", flush=True)
        return False
    c = json.load(open(CFG))
    m = EmailMessage()
    m["Subject"] = subject
    m["From"] = c["user"]
    m["To"] = c["to"]
    m.set_content(body)
    port = int(c.get("port", 465))
    for attempt in range(1, 4):
        try:
            if port == 465:
                with smtplib.SMTP_SSL(c["host"], port, context=ssl.create_default_context(), timeout=30) as s:
                    s.login(c["user"], c["password"]); s.send_message(m)
            else:
                with smtplib.SMTP(c["host"], port, timeout=30) as s:
                    s.starttls(context=ssl.create_default_context())
                    s.login(c["user"], c["password"]); s.send_message(m)
            print(f"[notify] 발송 완료 -> {c['to']}", flush=True)
            return True
        except (smtplib.SMTPException, socket.error, ssl.SSLError) as e:
            print(f"[notify] 시도 {attempt} 실패: {type(e).__name__}: {e}", flush=True)
            if attempt < 3: time.sleep(20)
    return False

if __name__ == "__main__":
    subj = sys.argv[1] if len(sys.argv) > 1 else "exp256 알림"
    src = sys.argv[2] if len(sys.argv) > 2 else "-"
    body = sys.stdin.read() if src == "-" else open(src, errors="ignore").read()
    sys.exit(0 if send(subj, body[:100000]) else 1)
