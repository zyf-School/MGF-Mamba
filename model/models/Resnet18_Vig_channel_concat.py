# from vig_pytorch.pyramid_vig_zyf import pvig_ti_224_gelu as vig
from model.models.pyramid_vig_zyf_channel import pvig_ti_224_gelu as vig
from torchvision import models
import torch
import torch.nn as nn
import timm
from functools import partial
import torch.nn.functional as F
from torchinfo import summary

nonlinearity = partial(F.relu, inplace=True)


class Vig_ti_backbone(nn.Module):
    def __init__(self):
        super(Vig_ti_backbone, self).__init__()

        # Instantiate the model
        self.vig_ti = vig()

        # Extract each layer from the model and assign to self
        self.stem = self.vig_ti.stem
        self.pos_embed = self.vig_ti.pos_embed

        self.layer1 = self.vig_ti.backbone[0:2]  # Assuming the first 2 layers are in layer1
        self.downsample1 = self.vig_ti.backbone[2]
        self.layer2 = self.vig_ti.backbone[3:5]  # Assuming the next 2 layers are in layer2
        self.downsample2 = self.vig_ti.backbone[5]
        self.layer3 = self.vig_ti.backbone[6:12]  # Assuming the next 6 layers are in layer3
        self.downsample3 = self.vig_ti.backbone[12]
        self.layer4 = self.vig_ti.backbone[13:15]  # Assuming the final 2 layers are in layer4

        self.prediction = self.vig_ti.prediction

    def forward(self, x):
        x = self.stem(x)
        # print(f"shape after stem: {x.shape}")

        x += self.pos_embed
        # print(f"after adding pos_embed: {x.shape}")

        x1 = self.layer1(x)
        # print(f"after layer1: {x1.shape}")
        x2 = self.downsample1(x1)
        x2 = self.layer2(x2)
        # print(f"after layer2: {x2.shape}")

        x3 = self.downsample2(x2)
        x3 = self.layer3(x3)
        # print(f"after layer3: {x3.shape}")


        x4 = self.downsample3(x3)
        x4 = self.layer4(x4)
        # print(f"after layer4: {x4.shape}")

        return x1, x2, x3, x4

# model = Vig_ti_backbone()
# x = torch.randn(2, 1, 768, 768)
# x1,x2,x3,x4 = model(x)
# print(f"x1 output shape: {x1.shape}")
# print(f"x2 output shape: {x2.shape}")
# print(f"x3 output shape: {x3.shape}")
# print(f"x4 output shape: {x4.shape}")

class ResNet(nn.Module):
    def __init__(self, num_classes=7):
        super(ResNet, self).__init__()

        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        self.firstconv = resnet.conv1
        self.firstbn = resnet.bn1
        self.firstrelu = resnet.relu
        self.firstmaxpool = resnet.maxpool
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4

    def forward(self, x):
        # Encoder
        x1 = self.firstconv(x)
        x1 = self.firstbn(x1)
        x1 = self.firstrelu(x1)
        x1 = self.firstmaxpool(x1)

        e1 = self.encoder1(x1)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        return e1, e2, e3, e4


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, n_filters):
        super(DecoderBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, in_channels // 4, 1)
        self.norm1 = nn.BatchNorm2d(in_channels // 4)
        self.relu1 = nonlinearity

        self.deconv2 = nn.ConvTranspose2d(in_channels // 4, in_channels // 4, 3, stride=2, padding=1, output_padding=1)
        self.norm2 = nn.BatchNorm2d(in_channels // 4)
        self.relu2 = nonlinearity

        self.conv3 = nn.Conv2d(in_channels // 4, n_filters, 1)
        self.norm3 = nn.BatchNorm2d(n_filters)
        self.relu3 = nonlinearity

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)
        x = self.deconv2(x)
        x = self.norm2(x)
        x = self.relu2(x)
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.relu3(x)
        return x


class Multimodality(nn.Module):
    def __init__(self, num_classes=6):
        super(Multimodality, self).__init__()
        filters = [64, 128, 256, 512]
        self.resnet18 = ResNet()
        self.vig = Vig_ti_backbone()
        self.decoder4 = DecoderBlock(filters[3], filters[2])
        self.decoder3 = DecoderBlock(filters[2], filters[1])
        self.decoder2 = DecoderBlock(filters[1], filters[0])
        self.decoder1 = DecoderBlock(filters[0], filters[0])
        self.finaldeconv1 = nn.ConvTranspose2d(filters[0], 32, 4, 2, 1)
        self.finalrelu1 = nonlinearity
        self.finalconv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.finalrelu2 = nonlinearity
        self.finalconv3 = nn.Conv2d(32, num_classes, 3, padding=1)

        self.reduce_channel1 = nn.Conv2d(in_channels=128,out_channels=64,kernel_size=1)
        self.reduce_channel2 = nn.Conv2d(in_channels=256, out_channels=128, kernel_size=1)
        self.reduce_channel3 = nn.Conv2d(in_channels=512, out_channels=256, kernel_size=1)
        self.reduce_channel4 = nn.Conv2d(in_channels=1024, out_channels=512, kernel_size=1)

    def forward(self, rgb, dsm):
        rgb1, rgb2, rgb3, rgb4 = self.resnet18(rgb)
        dsm1, dsm2, dsm3, dsm4 = self.vig(dsm)
        fusion1 = torch.concat([rgb1,dsm1],dim=1)
        fusion1 = self.reduce_channel1(fusion1)
        fusion2 = torch.concat([rgb2,dsm2],dim=1)
        fusion2 = self.reduce_channel2(fusion2)
        fusion3 = torch.concat([rgb3,dsm3],dim=1)
        fusion3 = self.reduce_channel3(fusion3)
        fusion4 = torch.concat([rgb4,dsm4],dim=1)
        fusion4 = self.reduce_channel4(fusion4)

        fusion = self.decoder4(fusion4)
        fusion = self.decoder3(fusion)
        fusion = self.decoder2(fusion)
        fusion = self.decoder1(fusion)


        out = self.finaldeconv1(fusion)
        out = self.finalrelu1(out)
        out = self.finalconv2(out)
        out = self.finalrelu2(out)
        out = self.finalconv3(out)
        return out




# torch.Size([2, 64, 128, 128])
# torch.Size([2, 128, 64, 64])
# torch.Size([2, 256, 32, 32])
# torch.Size([2, 512, 16, 16])
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# rgb = torch.randn(2,3,512,512)
# rgb = rgb.to(device)
# dsm = torch.randn(2,1,512,512)
# dsm = dsm.to(device)
# model = Multimodality()
# model.to(device)
# summary(model,[(2,3,512,512),(2,1,512,512)])
# out = model(rgb,dsm)
# print(out.shape)