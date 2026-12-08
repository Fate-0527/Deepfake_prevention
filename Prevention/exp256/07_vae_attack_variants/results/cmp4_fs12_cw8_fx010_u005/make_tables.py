import csv, statistics as st, sys
R="/data2/deepfake/exp256/results"
M=["simswap","blendswap","uniface","instantid","diffswap","diffface","qwen2509","qwen2511","klein4b","klein9b"]
FAM={"GAN":M[0:3],"Diff":M[3:6],"DiT":M[6:10]}
TA=0.23769962787628174
SETS={"6":["img00000025","img00000010","img00000039","img00000006","img00000038","img00000017"],"25":["img00000025"]}
def load(p):
    try: return {(r["cond"],r["id"]):r for r in csv.DictReader(open(p))}
    except FileNotFoundError: return {}
METH=[("FS ε12","m256","fs12"),("CW-8 (Qwen VAE·마스크·r50, L∞8)","m256","o800e8"),("FLUX τ.10 + r50","fx","FX010"),("앙상블 단독 τ_id .05","dc","U005")]
SRC={"m256":lambda m:f"{R}/matrix256/{m}.csv","fx":lambda m:f"{R}/fxlad256_n6/swap_{m}.csv","dc":lambda m:f"{R}/decoy256_p1/swap_{m}.csv"}
PROT={"m256":f"{R}/matrix256/prot.csv","fx":f"{R}/fxlad256_n6/prot.csv","dc":f"{R}/decoy256_p1/prot.csv"}
def fl(x): return None if x in ("",None) else float(x)
def metr(src,cond,m,ids):
    d=load(SRC[src](m)); out={k:[] for k in ["psnr","ssim","ism","cidr","arc","vgg","rec","ism0","arc0","vgg0","rec0"]}
    for i in ids:
        c,p=d.get(("clean",i)),d.get((cond,i))
        if not c or not p: return None
        Lc,Lp=fl(c["irse_loss"]),fl(p["irse_loss"])
        out["psnr"].append(fl(p["psnr_cc"])); out["ssim"].append(fl(p["ssim_cc"]))
        out["ism"].append(1-Lp); out["cidr"].append(max(0,1-Lc/Lp) if Lp>0 else 0)
        out["arc"].append(fl(p["arc_sp"])); out["vgg"].append(fl(p["vgg_sp"])); out["rec"].append(fl(p["arc_sp"])>=TA)
        out["ism0"].append(1-Lc); out["arc0"].append(fl(c["arc_sp"])); out["vgg0"].append(fl(c["vgg_sp"])); out["rec0"].append(fl(c["arc_sp"])>=TA)
    return {k:(st.mean([float(x) for x in v if x is not None]) if v and all(x is not None for x in v) else None) for k,v in out.items()}
def fmt(v,d=3): return "–" if v is None else f"{v:.{d}f}"
L=[]; s=L.append
for key,ids in SETS.items():
    n=len(ids)
    s(f"\n## {'6장 (img25·10·39·06·38·17)' if n==6 else 'img25 1장'} — 같은 장·같은 clean 합성\n")
    s("### ① 원본 vs 보호본 (PSNR↑ / SSIM↑)\n")
    s("| 방법 | PSNR | SSIM |"); s("|---|---:|---:|")
    for lab,src,cond in METH:
        P=load(PROT[src]); rows=[P.get((cond,i)) for i in ids]
        if any(r is None for r in rows): s(f"| {lab} | – | – |"); continue
        s(f"| {lab} | {st.mean(float(r['psnr']) for r in rows):.2f} | {st.mean(float(r['ssim']) for r in rows):.4f} |")
    res={(lab,m):metr(src,cond,m,ids) for lab,src,cond in METH for m in M}
    def famavg(lab,k,fam):
        v=[res[(lab,m)][k] for m in FAM[fam] if res[(lab,m)] and res[(lab,m)][k] is not None]
        return (st.mean(v),len(v)) if v else (None,0)
    def allavg(lab,k):
        v=[res[(lab,m)][k] for m in M if res[(lab,m)] and res[(lab,m)][k] is not None]
        return (st.mean(v),len(v)) if v else (None,0)
    for title,keys,cleankeys in [("② 원본 합성 vs 보호본 합성 (PSNR↓ / SSIM↓)",["psnr","ssim"],None),
                                  ("③ 소스 vs 보호본 합성 (ISM↓ / CIDR↑)",["ism","cidr"],["ism0"]),
                                  ("④ 보호본 합성 얼굴 인식 (ArcFace cos↓ / VGG-Face cos↓)",["arc","vgg"],["arc0","vgg0"])]:
        s(f"\n### {title}\n")
        hdr="| 모델 |"+("| No defense |" if cleankeys else "")
        cols=(["No defense"] if cleankeys else [])+[lab for lab,_,_ in METH]
        s("| 모델 | "+" | ".join(cols)+" |"); s("|---|"+"---:|"*len(cols))
        for m in M+["GAN avg","Diff avg","DiT avg","Average"]:
            cells=[]
            if m in M:
                if cleankeys:
                    r0=res[(METH[0][0],m)]; cells.append("/".join(fmt(r0[k]) if r0 else "–" for k in cleankeys) if len(cleankeys)>1 else fmt(r0[cleankeys[0]]) if r0 else "–")
                for lab,_,_ in METH:
                    r=res[(lab,m)]; cells.append("–" if r is None else " / ".join(fmt(r[k],1 if k=="psnr" else 3) for k in keys))
            else:
                fam={"GAN avg":"GAN","Diff avg":"Diff","DiT avg":"DiT"}.get(m)
                if cleankeys:
                    v=[famavg(METH[0][0],k,fam) if fam else allavg(METH[0][0],k) for k in cleankeys]
                    cells.append("/".join(fmt(x[0]) for x in v))
                for lab,_,_ in METH:
                    v=[famavg(lab,k,fam) if fam else allavg(lab,k) for k in keys]
                    nn=v[0][1]; tot=len(FAM[fam]) if fam else len(M)
                    cells.append(" / ".join(fmt(x[0],1 if k=="psnr" else 3) for x,k in zip(v,keys))+("" if nn==tot else f" ({nn}/{tot})"))
            s(f"| {'**'+m+'**' if m not in M else m} | "+" | ".join(cells)+" |")
    s(f"\n### ArcFace FAR 0.1% (th {TA:.3f}) 인식된 합성 수 (소스로 인식 = 보호 실패, 모델×장)\n")
    s("| 방법 | GAN | Diff | DiT | 전체 |"); s("|---|---:|---:|---:|---:|")
    for lab,src,cond in [("No defense","m256","clean")]+METH:
        cnt={}
        for fam,ms in FAM.items():
            a=b=0
            for m in ms:
                r=res[(METH[0][0] if lab=="No defense" else lab,m)]
                if r is None: continue
                a+=round((r["rec0"] if lab=="No defense" else r["rec"])*n); b+=n
            cnt[fam]=(a,b)
        A=sum(v[0] for v in cnt.values()); B=sum(v[1] for v in cnt.values())
        if B==0: continue
        s(f"| {lab} | "+" | ".join(f"{a}/{b}" if b else "–" for a,b in cnt.values())+f" | {A}/{B} ({100*A/B:.0f}%) |")
open(sys.argv[1],"w").write("# 4방법 비교 — FaceShield ε12 · CW-8(Qwen VAE·마스크) · FLUX τ.10+r50 · 앙상블 단독\n\n같은 장·같은 clean 합성(런 간 clean 합성 일치 확인, DiffFace 만 재실행 잡음). 빈칸(–) = 그 런에 없음: 앙상블 단독은 img25 만, FLUX·앙상블은 qwen2509 미실행, 앙상블은 klein4b 미실행. 평균 괄호 = 포함 모델 수.\n"+"\n".join(L)+"\n")
print("ok")
