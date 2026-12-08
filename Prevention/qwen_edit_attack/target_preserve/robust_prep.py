# -*- coding: utf-8 -*-
"""Make robustness-test variants of a protected image: JPEG compression and resize round-trip.
These simulate an attacker downloading/recompressing the protected image before swapping.
Run: python target_preserve/robust_prep.py protect_eps016
"""
import os, sys
from PIL import Image
HERE=os.path.dirname(os.path.abspath(__file__)); PROTD=os.path.join(HERE,"protected")
stem=sys.argv[1] if len(sys.argv)>1 else "protect_eps016"
im=Image.open(os.path.join(PROTD,stem+".png")).convert("RGB"); W,H=im.size

# JPEG q75 round-trip
jp=os.path.join(PROTD,stem+"_jpeg75.png")
im.save(os.path.join(PROTD,"_tmp.jpg"),quality=75); Image.open(os.path.join(PROTD,"_tmp.jpg")).save(jp)
os.remove(os.path.join(PROTD,"_tmp.jpg"))
# resize 0.5x -> back (bicubic)
rs=os.path.join(PROTD,stem+"_rs.png")
im.resize((W//2,H//2),Image.BICUBIC).resize((W,H),Image.BICUBIC).save(rs)
# JPEG q50 (harsher)
jp2=os.path.join(PROTD,stem+"_jpeg50.png")
im.save(os.path.join(PROTD,"_tmp.jpg"),quality=50); Image.open(os.path.join(PROTD,"_tmp.jpg")).save(jp2)
os.remove(os.path.join(PROTD,"_tmp.jpg"))
print("wrote", os.path.basename(jp), os.path.basename(rs), os.path.basename(jp2))
