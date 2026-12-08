p = "attack_ensemble.py"
s = open(p).read()

old = '                if sv.item()<=TAU_VAE and sa.item()<=TAU_ARC and sn.item()<=TAU_ARC and float(cost)<best["cost"]:'
new = ('                _ok=((sv.item()<=TAU_VAE) or LAM_VAE==0) and ((sa.item()<=TAU_ARC) or LAM_ARC==0) and ((sn.item()<=TAU_ARC) or LAM_NET==0)\n'
       '                if _ok and float(cost)<best["cost"]:')
assert old in s, "success-criterion pattern not found"
s = s.replace(old, new)

old2 = 'if LIMIT: srcs=srcs[:LIMIT]'
new2 = ('if LIMIT: srcs=srcs[:LIMIT]\n'
        'SHARD=int(os.environ.get("SHARD","0")); NSHARD=int(os.environ.get("NSHARD","1"))\n'
        'srcs=srcs[SHARD::NSHARD]\n'
        'print(f"[shard {SHARD}/{NSHARD}] {len(srcs)} imgs", flush=True)')
assert old2 in s, "shard anchor not found"
s = s.replace(old2, new2)

open(p, "w").write(s)
print("PATCHED OK")
