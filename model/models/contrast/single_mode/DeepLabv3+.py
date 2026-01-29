import segmentation_models_pytorch as smp
import torch

net = smp.DeepLabV3Plus(encoder_name='resnet18',)
x = torch.randn(2,3,512,512)
out = net(x)
print(out.shape)