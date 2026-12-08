import sys, os, torch
sys.path.insert(0, ".")
from PIL import Image
from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights
from data.data_utils import add_special_tokens, pil_img2rgb
from data.transforms import ImageTransform
from inferencer import InterleaveInferencer
from modeling.autoencoder import load_ae
from modeling.bagel import (BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel)
from modeling.qwen2 import Qwen2Tokenizer

MP=os.path.expanduser("~/.cache/huggingface/hub/models--ByteDance-Seed--BAGEL-7B-MoT/snapshots/5019f57d168e5816e8f3f701b17cc816bb7cf24b")
R="/data2/deepfake/DeepFake_Prevention/Prevention/"; OUTD=R+"cross_model_ablation/results/"

llm_config=Qwen2Config.from_json_file(os.path.join(MP,"llm_config.json"))
llm_config.qk_norm=True; llm_config.tie_word_embeddings=False; llm_config.layer_module="Qwen2MoTDecoderLayer"
vit_config=SiglipVisionConfig.from_json_file(os.path.join(MP,"vit_config.json")); vit_config.rope=False; vit_config.num_hidden_layers-=1
vae_model,vae_config=load_ae(local_path=os.path.join(MP,"ae.safetensors"))
config=BagelConfig(visual_gen=True,visual_und=True,llm_config=llm_config,vit_config=vit_config,vae_config=vae_config,
                   vit_max_num_patch_per_side=70,connector_act='gelu_pytorch_tanh',latent_patch_size=2,max_latent_size=64)
with init_empty_weights():
    language_model=Qwen2ForCausalLM(llm_config); vit_model=SiglipVisionModel(vit_config)
    model=Bagel(language_model,vit_model,config)
    model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config,meta=True)
tokenizer=Qwen2Tokenizer.from_pretrained(MP); tokenizer,new_token_ids,_=add_special_tokens(tokenizer)
vae_transform=ImageTransform(1024,512,16); vit_transform=ImageTransform(980,224,14)

device_map=infer_auto_device_map(model, max_memory={0:"44GiB","cpu":"120GiB"}, no_split_module_classes=["Bagel","Qwen2MoTDecoderLayer"])
for k in ['language_model.model.embed_tokens','time_embedder','latent_pos_embed','vae2llm','llm2vae','connector','vit_pos_embed']:
    device_map[k]=device_map.get('language_model.model.embed_tokens',"cuda:0") if 'language_model.model.embed_tokens' in device_map else "cuda:0"
os.makedirs("offload",exist_ok=True)
model=load_checkpoint_and_dispatch(model,checkpoint=os.path.join(MP,"ema.safetensors"),device_map=device_map,
        offload_buffers=True,offload_folder="offload",dtype=torch.bfloat16,force_hooks=True).eval()
inf=InterleaveInferencer(model=model,vae_model=vae_model,tokenizer=tokenizer,vae_transform=vae_transform,vit_transform=vit_transform,new_token_ids=new_token_ids)
print("BAGEL loaded", flush=True)

src=Image.open(R+"qwen_edit_attack/data/source.webp").convert("RGB")
tgt=Image.open(R+"qwen_edit_attack/data/target.jpg").convert("RGB").resize(src.size)
TGT_T=vae_transform.resize_transform(pil_img2rgb(tgt))   # target at source geometry, transformed
PROMPT="Change the background to a snowy mountain, keep the person the same."

MODE={"m":"baseline"}
orig=inf.update_context_image
def uci(image, gc, vae=True, vit=True):
    m=MODE["m"]
    if m=="baseline": return orig(image, gc, vae=vae, vit=vit)
    if m=="no_VAE":   # VAE=target, ViT=source
        gc=orig(TGT_T, gc, vae=True, vit=False); return orig(image, gc, vae=False, vit=True)
    if m=="no_VIT":   # VAE=source, ViT=target
        gc=orig(image, gc, vae=True, vit=False); return orig(TGT_T, gc, vae=False, vit=True)
inf.update_context_image=uci

for m in ["baseline","no_VIT","no_VAE"]:
    MODE["m"]=m
    out=inf.interleave_inference([src, PROMPT], understanding_output=False, think=False,
                                 cfg_text_scale=4.0, cfg_img_scale=1.5, num_timesteps=50)
    img=[o for o in out if isinstance(o, Image.Image)][-1]
    img.save(OUTD+f"bagel_{m}.png"); print("SAVED bagel_"+m, flush=True)
print("DONE")
