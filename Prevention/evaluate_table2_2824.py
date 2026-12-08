# -*- coding: utf-8 -*-
"""Experiment 1.2 - Identity cloaking on the source face (NullSwap / ID-Eraser protocol).

Query : the 2,824 CelebA-HQ test images (CelebA original index >= 182638),
        either clean or protected by one of the defenses.
Gallery: one mean embedding per CelebA-HQ identity, built from clean images.
Metric : Top-1 / Top-5 identification accuracy (lower = better cloaking).

Backbones: ArcFace (insightface antelopev2), FaceNet / VGG-Face / SFace (DeepFace).

INTERPRETERS -- the two backbone families live in different envs, so run them separately:
  arcface                    -> /home/deepfake/miniforge3/envs/instantid/bin/python
  facenet / vggface / sface  -> /data2/cache/pipeline/envs/frscore/bin/python
The .npz caches are interpreter-independent, so the per-backbone runs compose freely.
Measured gallery cost (30,000 images, 8 cores, nice 10): arcface 0.49 s/img (4.1 h),
vggface 0.85 (7.1 h), facenet 0.87 (7.2 h), sface 0.61 (5.1 h).

Identity labels come from the official CelebA annotation
/data2/FaceDataset/CelebA_HQ/identity_CelebA.txt (202,599 lines, md5 32bd1bd6...).
Joined against CelebA-HQ-to-CelebA-mapping.txt this covers all 30,000 HQ images with
zero misses and yields exactly the protocol's 6,217 gallery identities, so
--gallery_mode loo is the correct (and only workable) setting: the 604 test identities
are disjoint from the 5,613 train-side ones, which makes 'train' mode score 0 by
construction.

Embeddings are cached per (backbone, image-set) as .npz so runs are resumable and
so the expensive gallery pass is paid only once across all defenses.

Usage:
  python evaluate_table2_2824.py --defense clean --backbones arcface facenet vggface sface
  python evaluate_table2_2824.py --defense ours \
      --query_dir /data2/deepfake/fsbench/prot/celebahq_test2824_cw8
"""

import os, sys, argparse, json, time

# Keep DeepFace/TensorFlow off the GPUs by default -- the CW-8 attack owns them.
if os.environ.get("T2_ALLOW_GPU", "0") != "1":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import cv2

MAPPING_DEFAULT = "/data2/FaceDataset/CelebA_HQ/CelebA-HQ-to-CelebA-mapping.txt"
IDENTITY_DEFAULT = "/data2/FaceDataset/CelebA_HQ/identity_CelebA.txt"
HQ_IMG_DEFAULT = "/data2/FaceDataset/CelebA_HQ/1024"
OUT_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention/paper/results"
CACHE_DIR = "/data2/deepfake/DeepFake_Prevention/Prevention/paper/results/emb_cache"

TEST_ORIG_MIN = 182638  # standard CelebA test partition boundary

DEEPFACE_NAMES = {"facenet": "Facenet", "vggface": "VGG-Face", "sface": "SFace"}
ALL_BACKBONES = ["arcface", "facenet", "vggface", "sface"]


# ---------------------------------------------------------------- dataset index

def load_hq_index(mapping_path):
    """Return {hq_idx: orig_file} for all 30,000 CelebA-HQ images."""
    idx2orig = {}
    with open(mapping_path) as f:
        for line in f.readlines()[1:]:
            p = line.split()
            if len(p) >= 3:
                idx2orig[int(p[0])] = (int(p[1]) + 1, p[2])
    return idx2orig


def load_identities(identity_txt):
    """Return {orig_file: identity_id} from the official CelebA annotation."""
    if not os.path.exists(identity_txt):
        sys.exit(
            f"[FATAL] identity annotation not found: {identity_txt}\n"
            "        This is the official CelebA 'identity_CelebA.txt' "
            "(202,599 lines, '<file>.jpg <id>').\n"
            "        Experiment 1.2 cannot be scored without it."
        )
    m = {}
    with open(identity_txt) as f:
        for line in f:
            p = line.split()
            if len(p) == 2:
                m[p[0]] = int(p[1])
    return m


def build_split(mapping_path, identity_txt):
    idx2orig = load_hq_index(mapping_path)
    file2id = load_identities(identity_txt)

    query, gallery_pool = [], []
    missing = 0
    for hq_idx, (orig_num, orig_file) in idx2orig.items():
        ident = file2id.get(orig_file)
        if ident is None:
            missing += 1
            continue
        rec = {"hq": f"img{hq_idx:08d}", "id": ident}
        (query if orig_num >= TEST_ORIG_MIN else gallery_pool).append(rec)

    query.sort(key=lambda r: r["hq"])
    gallery_pool.sort(key=lambda r: r["hq"])
    if missing:
        print(f"[warn] {missing} CelebA-HQ images had no identity label", flush=True)
    return query, gallery_pool


# ---------------------------------------------------------------- embeddings

class Embedder:
    def __init__(self, backbone):
        self.backbone = backbone
        self.app = None
        if backbone == "arcface":
            from insightface.app import FaceAnalysis
            root = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
            if not os.path.isdir(root):
                root = "/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
            self.app = FaceAnalysis(name="antelopev2", root=root,
                                    providers=["CPUExecutionProvider"],
                                    allowed_modules=["detection", "recognition"])
            self.app.prepare(ctx_id=-1, det_size=(320, 320))
            self.app.det_model.det_thresh = 0.05
        else:
            try:
                from deepface import DeepFace
            except ImportError:
                sys.exit(
                    f"[FATAL] backbone '{backbone}' needs DeepFace, which is NOT in this "
                    "interpreter.\n"
                    "        DeepFace lives only in the frscore env (the one that ran\n"
                    "        evaluate_experiments_13_14.py). Re-run with:\n"
                    "          /data2/cache/pipeline/envs/frscore/bin/python "
                    "evaluate_table2_2824.py ...\n"
                    "        Do NOT pip-install deepface into the instantid env."
                )
            self._df = DeepFace
            self._name = DEEPFACE_NAMES[backbone]

    def __call__(self, path):
        if not os.path.exists(path):
            return None
        try:
            if self.backbone == "arcface":
                im = cv2.imread(path)
                if im is None:
                    return None
                faces = self.app.get(im)
                if not faces:
                    return None
                best = max(faces, key=lambda x: (x["bbox"][2] - x["bbox"][0]) *
                                                (x["bbox"][3] - x["bbox"][1]))
                emb = np.asarray(best["embedding"], dtype=np.float32)
            else:
                rep = self._df.represent(img_path=path, model_name=self._name,
                                         enforce_detection=False)
                if not rep:
                    return None
                emb = np.asarray(rep[0]["embedding"], dtype=np.float32)
        except Exception:
            return None
        n = np.linalg.norm(emb)
        return None if n == 0 else emb / n


def embed_set(backbone, records, path_of, cache_tag, force=False):
    """Embed a list of records, caching to an .npz keyed by record hq id."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"{backbone}__{cache_tag}.npz")
    done = {}
    if os.path.exists(cache) and not force:
        z = np.load(cache, allow_pickle=True)
        done = {k: z[k] for k in z.files}
        print(f"[{backbone}/{cache_tag}] cache hit: {len(done)} embeddings", flush=True)

    todo = [r for r in records if r["hq"] not in done]
    if todo:
        emb = Embedder(backbone)
        t0 = time.time()
        for i, r in enumerate(todo, 1):
            e = emb(path_of(r["hq"]))
            done[r["hq"]] = np.zeros(0, np.float32) if e is None else e
            if i % 200 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[{backbone}/{cache_tag}] {i}/{len(todo)} "
                      f"({el/i:.2f}s/img, ETA {(len(todo)-i)*el/i/60:.1f}m)", flush=True)
            if i % 1000 == 0:
                np.savez_compressed(cache, **done)
        np.savez_compressed(cache, **done)

    n_fail = sum(1 for r in records if done[r["hq"]].size == 0)
    if n_fail:
        print(f"[{backbone}/{cache_tag}] {n_fail}/{len(records)} detection failures", flush=True)
    return done


def resolve_query_path(query_dir, hq, fallback_dir):
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(query_dir, hq + ext)
        if os.path.exists(p):
            return p
    for ext in (".jpg", ".jpeg", ".png"):
        p = os.path.join(fallback_dir, hq + ext)
        if os.path.exists(p):
            return p
    return os.path.join(query_dir, hq + ".png")


# ---------------------------------------------------------------- scoring

def score(query_recs, query_embs, gallery_recs, gal_embs, mode, singleton="skip"):
    """Top-1/Top-5 identification accuracy over the query set.

    179 of the 2,824 test images are the *only* CelebA-HQ image of their identity.
    Under leave-one-out their identity has no gallery entry left, so they can never
    be matched. `singleton` decides what to do with them:
      'skip' -- exclude from the denominator (n = 2,645; the honest rate)
      'miss' -- keep them and count them as errors (n = 2,824, caps Acc@1 at 93.7%)
    Both are reported so the choice is never silent.
    """
    # Per-identity clean embedding lists. In 'loo' mode gallery_recs already
    # contains the query images (gallery = every clean CelebA-HQ image); each
    # query's own vector is subtracted back out below, so it must not be added
    # a second time here or the subtraction would leave one copy behind.
    pool = {}
    for r in gallery_recs:
        e = gal_embs[r["hq"]]
        if e.size:
            pool.setdefault(r["id"], []).append((r["hq"], e))

    ids = sorted(pool)
    id_pos = {v: i for i, v in enumerate(ids)}
    # Precompute the summed (unnormalized) embedding and count per identity so a
    # leave-one-out gallery can be formed by subtracting the query's own vector.
    dim = len(next(iter(pool.values()))[0][1])
    sums = np.zeros((len(ids), dim), np.float32)
    counts = np.zeros(len(ids), np.int32)
    own = {}
    for ident, items in pool.items():
        i = id_pos[ident]
        for hq, e in items:
            sums[i] += e
            counts[i] += 1
            own[hq] = i

    ids_arr = np.asarray(ids)
    top1 = top5 = evaluated = 0
    n_singleton = n_nodetect = 0
    for r in query_recs:
        q = query_embs[r["hq"]]
        if q.size == 0 or r["id"] not in id_pos:
            n_nodetect += 1
            continue  # detection failure or identity absent from gallery
        S = sums.copy()
        C = counts.astype(np.float32).copy()
        if mode == "loo" and r["hq"] in own:
            i = own[r["hq"]]
            S[i] -= gal_embs[r["hq"]]
            C[i] -= 1
        keep = C > 0
        if not keep[id_pos[r["id"]]]:
            # This query was the sole image of its identity; nothing to match against.
            n_singleton += 1
            if singleton == "skip":
                continue
            evaluated += 1
            continue  # counted, always a miss
        M = S[keep] / C[keep, None]
        M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
        kept_ids = ids_arr[keep]

        sim = M @ q
        order = np.argsort(-sim)[:5]
        ranked = kept_ids[order]
        evaluated += 1
        if ranked[0] == r["id"]:
            top1 += 1
        if r["id"] in ranked:
            top5 += 1
    if n_singleton or n_nodetect:
        print(f"    [{mode}/{singleton}] singleton-identity queries={n_singleton}, "
              f"unmatchable/undetected={n_nodetect}", flush=True)

    if evaluated == 0:
        return 0.0, 0.0, 0
    return top1 / evaluated, top5 / evaluated, evaluated


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--defense", required=True,
                    help="label for the query set, e.g. clean / ours / cmua")
    ap.add_argument("--query_dir", default=None,
                    help="directory of protected queries; omit for --defense clean")
    ap.add_argument("--backbones", nargs="+", default=ALL_BACKBONES, choices=ALL_BACKBONES)
    ap.add_argument("--gallery_mode", default="loo", choices=["loo", "train"])
    ap.add_argument("--singleton", default="both", choices=["skip", "miss", "both"],
                    help="how to treat the 179 test images that are the only HQ image "
                         "of their identity (see score()); 'both' reports each")
    ap.add_argument("--mapping_path", default=MAPPING_DEFAULT)
    ap.add_argument("--identity_txt", default=IDENTITY_DEFAULT)
    ap.add_argument("--hq_dir", default=HQ_IMG_DEFAULT)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap query count")
    ap.add_argument("--force", action="store_true", help="ignore embedding caches")
    args = ap.parse_args()

    if args.defense != "clean" and not args.query_dir:
        sys.exit("[FATAL] --query_dir is required for a non-clean defense")

    query, gallery_pool = build_split(args.mapping_path, args.identity_txt)
    all_clean = query + gallery_pool
    n_ids_total = len({r["id"] for r in all_clean})
    n_ids_gallery = len({r["id"] for r in (all_clean if args.gallery_mode == "loo"
                                           else gallery_pool)})
    print(f"query={len(query)}  gallery images="
          f"{len(all_clean) if args.gallery_mode=='loo' else len(gallery_pool)}  "
          f"gallery identities={n_ids_gallery}  (total CelebA-HQ identities={n_ids_total})",
          flush=True)

    if args.limit:
        query = query[:args.limit]

    hq_path = lambda hq: resolve_query_path(args.hq_dir, hq, args.hq_dir)
    gal_recs = all_clean if args.gallery_mode == "loo" else gallery_pool

    rows = []
    for bb in args.backbones:
        gal_embs = embed_set(bb, gal_recs, hq_path,
                             f"celebahq_clean_{args.gallery_mode}", force=args.force)
        if args.defense == "clean":
            q_embs = {r["hq"]: gal_embs[r["hq"]] for r in query}
        else:
            qp = lambda hq: resolve_query_path(args.query_dir, hq, args.hq_dir)
            q_embs = embed_set(bb, query, qp, f"query_{args.defense}", force=args.force)

        modes = ["skip", "miss"] if args.singleton == "both" else [args.singleton]
        row = {"defense": args.defense, "backbone": bb,
               "gallery_mode": args.gallery_mode,
               "gallery_identities": n_ids_gallery}
        for sm in modes:
            a1, a5, n = score(query, q_embs, gal_recs, gal_embs, args.gallery_mode, sm)
            print(f"  -> {bb:8s} [{sm}] Acc@1={a1*100:.1f}%  Acc@5={a5*100:.1f}%  (n={n})",
                  flush=True)
            row[f"acc1_{sm}"] = round(a1, 4)
            row[f"acc5_{sm}"] = round(a5, 4)
            row[f"n_{sm}"] = n
        rows.append(row)

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"table_1_2_ident_{args.defense}.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
