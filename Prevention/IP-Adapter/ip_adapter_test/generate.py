import os
import cv2
import torch
from insightface.app import FaceAnalysis
from diffusers import StableDiffusionPipeline, DDIMScheduler

def main():
    # 1. 설정값 정의
    reference_image_path = "IMG_8265.jpg"  # 입력 얼굴 이미지 경로
    output_image_path = "output_result.png"   # 결과 저장 경로
    
    prompt = "A high-quality, cinematic portrait of a sharp-dressed person standing in a neon-lit futuristic library, 8k resolution, highly detailed skin texture"
    negative_prompt = "monochrome, lowres, bad anatomy, worst quality, low quality, blurry, deformed face"

    if not os.path.exists(reference_image_path):
        raise FileNotFoundError(f"'{reference_image_path}' 이미지가 존재하지 않습니다. 이미지를 먼저 준비해 주세요.")

    print("🚀 1. InsightFace 로드 중 (얼굴 특징 추출)...")
    # ONNX Runtime GPU 가속 활성화
    app = FaceAnalysis(name="buffalo_l", root='./', providers=['CUDAExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))

    # 레퍼런스 이미지에서 얼굴 임베딩 추출
    img = cv2.imread(reference_image_path)
    faces = app.get(img)
    
    if len(faces) == 0:
        raise ValueError("입력 이미지에서 인식된 얼굴이 없습니다. 다른 이미지를 사용해 주세요.")
    
    # 첫 번째로 검출된 얼굴의 임베딩 추출 후 텐서 변환
    faceid_embeds = torch.from_numpy(faces[0].normed_embedding).unsqueeze(0)

    print("🚀 2. Stable Diffusion 파이프라인 로드 중...")
    model_id = "runwayml/stable-diffusion-v1-5"
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id, 
        torch_dtype=torch.float16
    ).to("cuda")

    # 고품질 샘플링을 위한 DDIM 스케줄러 세팅
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    print("🚀 3. IP-Adapter-FaceID 가중치 로드 중...")
    # Hugging Face 허브에서 FaceID 가중치를 자동으로 다운로드하여 파이프라인에 결합합니다.
    pipe.load_ip_adapter(
        "h94/IP-Adapter-FaceID", 
        subfolder="", 
        weight_name="ip-adapter-faceid_sd15.bin"
    )
    
    # 얼굴 일관성 반영 비율 설정 (0.0 ~ 1.0)
    # 값이 너무 높으면 프롬프트 무시 경향이 있고, 지나치게 낮으면 얼굴이 안 닮아집니다. 기본 0.8 추천.
    pipe.set_ip_adapter_scale(0.8)

    print("🚀 4. 이미지 생성 시작 (Diffusion Process)...")
    generator = torch.Generator(device="cuda").manual_seed(42)
    
    with torch.inference_mode():
        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            ip_adapter_image_embeds=[faceid_embeds],
            num_inference_steps=30,
            guidance_scale=7.5,
            generator=generator
        ).images[0]

    # 결과 저장
    image.save(output_image_path)
    print(f"🎉 이미지 생성 완료! 저장 경로: {output_image_path}")

if __name__ == "__main__":
    main()