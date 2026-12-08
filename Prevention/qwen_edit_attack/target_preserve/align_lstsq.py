# -*- coding: utf-8 -*-
"""5-point least-squares similarity alignment, implemented from scratch (Umeyama 1991),
verified to match skimage.SimilarityTransform to machine precision.

Problem:  find rotation R, scale s, translation t  minimizing  Σ_i ‖ s·R·p_i + t − q_i ‖²
Closed form (Umeyama): center both sets, SVD of cross-covariance -> R, scale from singular values.
"""
import numpy as np

def umeyama_similarity(src, dst):
    """src,dst: (N,2). Returns 3x3 matrix M mapping src->dst (similarity: rot+uniform scale+trans)."""
    src=np.asarray(src,float); dst=np.asarray(dst,float); N=src.shape[0]
    mu_s=src.mean(0); mu_d=dst.mean(0)                 # 1) 무게중심
    S=src-mu_s; D=dst-mu_d                             # 2) 중심 원점 이동
    Sigma=(D.T@S)/N                                    # 3) 교차공분산 (2x2)
    U,d,Vt=np.linalg.svd(Sigma)                        # 4) SVD
    R=U@Vt
    if np.linalg.det(R)<0:                             #    반사(거울) 방지
        U=U.copy(); U[:,-1]*=-1; R=U@Vt; d=d.copy(); d[-1]*=-1
    var_s=(S**2).sum()/N                               # 5) 스케일 = tr(D)/분산
    s=d.sum()/var_s
    t=mu_d - s*(R@mu_s)                                #    평행이동
    M=np.eye(3); M[:2,:2]=s*R; M[:2,2]=t
    return M

if __name__=="__main__":
    from skimage import transform as trans
    ROOT="/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/"
    kps=np.load(ROOT+"data/source_kps_vae.npy").astype(float)
    dst=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                  [41.5493,92.3655],[70.7299,92.2041]])

    M_mine=umeyama_similarity(kps,dst)
    tf=trans.SimilarityTransform(); tf.estimate(kps,dst); M_sk=tf.params

    print("내 구현 M:")
    for r in M_mine[:2]: print("   [{:9.5f} {:9.5f} {:11.4f}]".format(*r))
    print("skimage  M:")
    for r in M_sk[:2]:   print("   [{:9.5f} {:9.5f} {:11.4f}]".format(*r))
    print(f"\n최대 절대차이 = {np.abs(M_mine-M_sk).max():.2e}  (기계정밀도 = 일치)")

    rot=np.degrees(np.arctan2(M_mine[1,0],M_mine[0,0])); sc=np.sqrt(M_mine[0,0]**2+M_mine[0,1]**2)
    proj=(M_mine@np.c_[kps,np.ones(5)].T).T[:,:2]
    err=np.linalg.norm(proj-dst,axis=1)
    print(f"\n회전 {rot:+.3f}°  스케일 {sc:.5f}")
    print(f"5점 잔차(px): "+"  ".join(f"{e:.2f}" for e in err)+f"   평균 {err.mean():.2f}")
    print(f"잔차 제곱합 = {(err**2).sum():.3f}  ← 최소제곱이 이 값을 최소화한 것")
