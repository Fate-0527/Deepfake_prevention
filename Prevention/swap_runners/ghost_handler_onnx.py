# -*- coding: utf-8 -*-
"""Ghost 의 mxnet 랜드마크 Handler 를 onnxruntime 으로 대체.
동일 모델(insightface 2d106det)을 런타임만 바꿔 부르며, 전처리·후처리 수식은
coordinate_reg/image_infer.py 의 get_without_detection_without_transform 을 그대로 옮겼다.
(mxnet 은 배포 중단 패키지라 설치 시 numpy 충돌 위험이 커 런타임만 교체)
"""
import cv2, numpy as np, onnxruntime as ort

M  = np.array([[0.57142857, 0., 32.], [0., 0.57142857, 32.]])
IM = np.array([[1.75, -0., -56.], [-0., 1.75, -56.]])

def _trans_points2d(pts, M):
    new = np.zeros((pts.shape[0], 2), dtype=np.float32)
    for i, p in enumerate(pts):
        p2 = np.array([p[0], p[1], 1.0], dtype=np.float32)
        new[i] = (M @ p2)[0:2]
    return new

class OnnxHandler:
    def __init__(self, onnx_path, im_size=192):
        self.sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.inp = self.sess.get_inputs()[0].name
        self.image_size = (im_size, im_size)

    def get_without_detection_without_transform(self, img):
        rimg = cv2.warpAffine(img, M, self.image_size, borderValue=0.0)
        rimg = cv2.cvtColor(rimg, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rimg, (2, 0, 1)).astype(np.float32)[None]
        pred = self.sess.run(None, {self.inp: blob})[-1][0].reshape((-1, 2))
        pred[:, 0:2] += 1
        pred[:, 0:2] *= (self.image_size[0] // 2)
        return _trans_points2d(pred, IM)
