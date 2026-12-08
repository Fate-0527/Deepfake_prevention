import json, os
E='/tmp/exp'
ism=json.load(open(f'{E}/ism_results.json'))
px=json.load(open(f'{E}/pixel_lpips_results.json'))
base={'prot_ours':'clean1024','prot_dfrap':'clean1024','prot_faceshield':'clean512'}
name={'prot_ours':'Ours (Ensemble)','prot_dfrap':'DF-RAP','prot_faceshield':'FaceShield'}
impkey={'prot_ours':'ours','prot_dfrap':'dfrap','prot_faceshield':'faceshield'}
models=['simswap','instantid','qwen']; mlab={'simswap':'SimSwap(GAN)','instantid':'InstantID(Diff)','qwen':'Qwen(VAE)'}
order=['prot_ours','prot_dfrap','prot_faceshield']
def g(d,m,s,k):
    try: return d[m][s][k]
    except: return None
def cidr(ic,ip):
    if ic is None or ip is None: return None
    return 1-(1-ic)/(1-ip)
lines=[]
lines.append('# N=30 Benchmark: 3 Defenses x 3 Swap Models x 6 Metrics\n')
lines.append('## Imperceptibility (원본 vs 보호본, per defense)\n')
lines.append('| Defense | res | MSE↓ | PSNR↑ | SSIM↑ | n |')
lines.append('|---|---|---|---|---|---|')
for s in order:
    d=px['imperceptibility'].get(impkey[s])
    if not d: continue
    r='1024' if base[s]=='clean1024' else '512'
    lines.append(f"| {name[s]} | {r} | {d['MSE']:.6f} | {d['PSNR']:.2f} | {d['SSIM']:.4f} | {d['n']} |")
lines.append('\n## Protection: ISM↓ / CIDR↑ / LPIPS↑ (defense x swap)\n')
hdr='| Defense | Metric | '+' | '.join(mlab[m] for m in models)+' |'
lines.append(hdr); lines.append('|'+'---|'*(len(models)+2))
# clean baselines
lines.append('| _clean1024_ | ISM | '+' | '.join(f"{g(ism,m,'clean1024','ism_mean'):.3f}" if g(ism,m,'clean1024','ism_mean') is not None else 'NA' for m in models)+' |')
lines.append('| _clean512_ | ISM | '+' | '.join(f"{g(ism,m,'clean512','ism_mean'):.3f}" if g(ism,m,'clean512','ism_mean') is not None else 'NA' for m in models)+' |')
for s in order:
    ism_r=[g(ism,m,s,'ism_mean') for m in models]
    cidr_r=[cidr(g(ism,m,base[s],'ism_mean'), g(ism,m,s,'ism_mean')) for m in models]
    lp_r=[g(px['lpips'],m,s,'lpips_mean') for m in models]
    def fmt(v): return f'{v:.3f}' if v is not None else 'NA'
    lines.append(f'| **{name[s]}** | ISM↓ | '+' | '.join(fmt(v) for v in ism_r)+' |')
    lines.append(f'|  | CIDR↑ | '+' | '.join(fmt(v) for v in cidr_r)+' |')
    lines.append(f'|  | LPIPS↑ | '+' | '.join(fmt(v) for v in lp_r)+' |')
txt='\n'.join(lines)
open(f'{os.path.dirname(__file__)}/../N30_table.md','w').write(txt)
print(txt)
