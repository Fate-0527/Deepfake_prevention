import sys, torch, os
DFRAP=os.path.dirname(os.path.abspath(__file__))
os.chdir(DFRAP); sys.path.insert(0, DFRAP); sys.path.insert(0, os.path.join(DFRAP,'SimSwap'))
sys.argv = ['x','--isTrain','false','--name','people','--which_epoch','latest','--crop_size','224',
            '--Arc_path','SimSwap/arcface_model/arcface_checkpoint.tar','--pic_a_path','x','--pic_b_path','x','--no_simswaplogo']
from utils.utils import Image2tensor, denorm
from SimSwap.options.test_options import TestOptions
from deepfakes import simswap_model, processorg_simswap
from attack import adv_attack
from torchvision.utils import save_image
device='cuda'
opt = TestOptions().parse()
simG = simswap_model(opt)
ori = Image2tensor(os.environ['SRC']).to(device)
img_att = processorg_simswap()[0]
prot = adv_attack(ori, img_att=img_att, model=simG, device=device, faketype='simswap', ComG=None, ComG_woj=None, comgan=False, epsilon=0.05)
save_image(denorm(prot), os.environ['OUT'])
print('DF_RAP_PROTECT_DONE', os.environ['OUT'], 'shape', tuple(prot.shape))
