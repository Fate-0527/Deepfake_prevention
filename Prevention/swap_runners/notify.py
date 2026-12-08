# -*- coding: utf-8 -*-
"""완료 알림 메일 발송. 자격증명은 ~/.claude_notify_creds (600)에서만 읽는다.
사용: python notify.py "제목" "본문"
"""
import os, sys, smtplib, ssl
from email.message import EmailMessage

CRED = os.path.expanduser('~/.claude_notify_creds')
cfg = {}
with open(CRED) as f:
    for line in f:
        if '=' in line:
            k, v = line.strip().split('=', 1); cfg[k] = v

msg = EmailMessage()
msg['Subject'] = sys.argv[1] if len(sys.argv) > 1 else '[DeepFake] 알림'
msg['From'] = cfg['SMTP_USER']; msg['To'] = cfg['SMTP_TO']
msg.set_content(sys.argv[2] if len(sys.argv) > 2 else '')

with smtplib.SMTP_SSL('smtp.gmail.com', 465, context=ssl.create_default_context()) as s:
    s.login(cfg['SMTP_USER'], cfg['SMTP_PASS'])
    s.send_message(msg)
print('메일 발송 완료 ->', cfg['SMTP_TO'])
