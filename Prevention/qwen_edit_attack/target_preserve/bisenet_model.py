# -*- coding: utf-8 -*-
"""BiSeNet (ResNet18) for face parsing — standard zllrunning/face-parsing.PyTorch architecture."""
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision

class ConvBNReLU(nn.Module):
    def __init__(s,i,o,k=3,st=1,pad=1):
        super().__init__(); s.conv=nn.Conv2d(i,o,k,st,pad,bias=False); s.bn=nn.BatchNorm2d(o)
    def forward(s,x): return F.relu(s.bn(s.conv(x)))

class BasicBlock(nn.Module):
    def __init__(s,i,o,st=1):
        super().__init__()
        s.conv1=nn.Conv2d(i,o,3,st,1,bias=False); s.bn1=nn.BatchNorm2d(o)
        s.conv2=nn.Conv2d(o,o,3,1,1,bias=False); s.bn2=nn.BatchNorm2d(o)
        s.downsample=None
        if i!=o or st!=1: s.downsample=nn.Sequential(nn.Conv2d(i,o,1,st,bias=False),nn.BatchNorm2d(o))
    def forward(s,x):
        r=x; y=F.relu(s.bn1(s.conv1(x))); y=s.bn2(s.conv2(y))
        if s.downsample is not None: r=s.downsample(x)
        return F.relu(y+r)

def layer(i,o,n,st):
    L=[BasicBlock(i,o,st)]+[BasicBlock(o,o,1) for _ in range(n-1)]; return nn.Sequential(*L)

class Resnet18(nn.Module):
    def __init__(s):
        super().__init__()
        s.conv1=nn.Conv2d(3,64,7,2,3,bias=False); s.bn1=nn.BatchNorm2d(64); s.maxpool=nn.MaxPool2d(3,2,1)
        s.layer1=layer(64,64,2,1); s.layer2=layer(64,128,2,2); s.layer3=layer(128,256,2,2); s.layer4=layer(256,512,2,2)
    def forward(s,x):
        x=s.maxpool(F.relu(s.bn1(s.conv1(x)))); x=s.layer1(x); f8=s.layer2(x); f16=s.layer3(f8); f32=s.layer4(f16)
        return f8,f16,f32

class AttentionRefinementModule(nn.Module):
    def __init__(s,i,o):
        super().__init__(); s.conv=ConvBNReLU(i,o,3,1,1)
        s.conv_atten=nn.Conv2d(o,o,1,bias=False); s.bn_atten=nn.BatchNorm2d(o); s.sig=nn.Sigmoid()
    def forward(s,x):
        f=s.conv(x); a=F.avg_pool2d(f,f.size()[2:]); a=s.sig(s.bn_atten(s.conv_atten(a))); return f*a

class ContextPath(nn.Module):
    def __init__(s):
        super().__init__(); s.resnet=Resnet18()
        s.arm16=AttentionRefinementModule(256,128); s.arm32=AttentionRefinementModule(512,128)
        s.conv_head32=ConvBNReLU(128,128); s.conv_head16=ConvBNReLU(128,128)
        s.conv_avg=ConvBNReLU(512,128,1,1,0)
    def forward(s,x):
        f8,f16,f32=s.resnet(x); H8,W8=f8.size()[2:]; H16,W16=f16.size()[2:]; H32,W32=f32.size()[2:]
        avg=F.avg_pool2d(f32,f32.size()[2:]); avg=s.conv_avg(avg); avg_up=F.interpolate(avg,(H32,W32),mode="nearest")
        f32a=s.arm32(f32)+avg_up; f32u=s.conv_head32(F.interpolate(f32a,(H16,W16),mode="nearest"))
        f16a=s.arm16(f16)+f32u;  f16u=s.conv_head16(F.interpolate(f16a,(H8,W8),mode="nearest"))
        return f8,f16u,f32u

class FeatureFusionModule(nn.Module):
    def __init__(s,i,o):
        super().__init__(); s.convblk=ConvBNReLU(i,o,1,1,0)
        s.conv1=nn.Conv2d(o,o//4,1,bias=False); s.conv2=nn.Conv2d(o//4,o,1,bias=False)
        s.relu=nn.ReLU(inplace=True); s.sig=nn.Sigmoid()
    def forward(s,fsp,fcp):
        f=s.convblk(torch.cat([fsp,fcp],1)); a=F.avg_pool2d(f,f.size()[2:])
        a=s.relu(s.conv1(a)); a=s.sig(s.conv2(a)); return f+f*a

class BiSeNetOutput(nn.Module):
    def __init__(s,i,mid,n):
        super().__init__(); s.conv=ConvBNReLU(i,mid,3,1,1); s.conv_out=nn.Conv2d(mid,n,1,bias=False)
    def forward(s,x): return s.conv_out(s.conv(x))

class BiSeNet(nn.Module):
    def __init__(s,n_classes):
        super().__init__(); s.cp=ContextPath(); s.ffm=FeatureFusionModule(256,256)
        s.conv_out=BiSeNetOutput(256,256,n_classes)
        s.conv_out16=BiSeNetOutput(128,64,n_classes); s.conv_out32=BiSeNetOutput(128,64,n_classes)
    def forward(s,x):
        H,W=x.size()[2:]; fsp,fcp8,fcp16=s.cp(x); fuse=s.ffm(fsp,fcp8)
        out=s.conv_out(fuse); return F.interpolate(out,(H,W),mode="bilinear",align_corners=True)
