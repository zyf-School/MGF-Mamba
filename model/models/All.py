import math
import torch
import numpy as np
import torch.nn as nn
from einops import rearrange
import torch.nn.functional as F
from mamba_ssm.modules.mamba_simple import Mamba
from model.models.pyramid_vig_zyf_channel_CAM4 import pvig_ti_224_gelu as vig
from torchvision import models
import timm
from functools import partial
from torchinfo import summary
from torch.utils.tensorboard import SummaryWriter


class ConvBNReLU1(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d, bias=False):
        super(ConvBNReLU1, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels),
            nn.ReLU6()
        )

class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, bias=False):
        super(Conv, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2)
        )

class SingleMambaBlock(nn.Module):
    def __init__(self, dim, H, W):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        # self.norm1 = nn.LayerNorm(dim)
        self.block = Mamba(dim, expand=2, d_state=16)

    def forward(self, input):
        # input: (B, N, C)
        skip = input
        input = self.norm(input)
        output = self.block(input)
        # output = self.norm1(output)
        return output + skip

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d,
                 groups=1, bias=False):
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2,
                      groups=groups),
            norm_layer(out_channels),
            nn.ReLU6()
        )

class ConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d,
                 bias=False):
        super(ConvBN, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels)
        )


class E_FFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, ksize=5, act_layer=nn.ReLU6, drop=0.):
        super(E_FFN, self).__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = ConvBNReLU(in_channels=in_features, out_channels=hidden_features, kernel_size=1)
        self.conv1 = ConvBNReLU(in_channels=hidden_features, out_channels=hidden_features, kernel_size=ksize,
                                groups=hidden_features)
        self.conv2 = ConvBNReLU(in_channels=hidden_features, out_channels=hidden_features, kernel_size=3,
                                groups=hidden_features)
        self.fc2 = ConvBN(in_channels=hidden_features, out_channels=out_features, kernel_size=1)
        self.act = act_layer()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x = self.fc2(x1 + x2)
        x = self.act(x)

        return x


class ChannelAtt(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ChannelAtt, self).__init__()
        self.conv_bn_relu = ConvBNReLU1(in_channels, out_channels, 3, stride=1)
        self.conv_1x1 = ConvBN(out_channels, out_channels, 1, stride=1)

    def forward(self, x, fre=False):
        """Forward function."""
        feat = self.conv_bn_relu(x)
        if fre:
            h, w = feat.size()[2:]
            h_tv = torch.pow(feat[..., 1:, :] - feat[..., :h - 1, :], 2)
            w_tv = torch.pow(feat[..., 1:] - feat[..., :w - 1], 2)
            atten = torch.mean(h_tv, dim=(2, 3), keepdim=True) + torch.mean(w_tv, dim=(2, 3), keepdim=True)
        else:
            atten = torch.mean(feat, dim=(2, 3), keepdim=True)
        atten = self.conv_1x1(atten)
        return feat, atten



class Mymamba(nn.Module):
    def __init__(self, dim, H, W, r=32):
        super(Mymamba, self).__init__()
        self.mamba = SingleMambaBlock(dim=dim, H=H, W=W)
        self.dim = dim
        self.Effn = E_FFN(in_features=dim)
        self.pool_channel = nn.Sequential(nn.Conv2d(dim, dim // 16, 1,1,0),
                                          nn.ReLU(),
                                          nn.Conv2d(dim // 16, dim, 1, 1, 0),
                                          nn.Sigmoid())

        self.r = r
        scale = (r * r) // dim
        self.g1 = nn.Parameter(torch.zeros(1))
        self.g2 = nn.Parameter(torch.zeros(1))
        self.spatial_mlp = nn.Sequential(nn.Linear(dim * scale, dim), nn.ReLU(),
                                         nn.Linear(dim, dim))
        self.spatial_att = ChannelAtt(dim, dim)
        self.context_mlp = nn.Sequential(
            *[nn.Linear(dim * scale, dim), nn.ReLU(), nn.Linear(dim, dim)])
        self.context_att = ChannelAtt(dim, dim)
        self.context_head = ConvBNReLU1(dim, dim, 3, stride=1)
        self.smooth = ConvBN(dim, dim, 3, stride=1)


    def forward(self, rgb, dsm):
        # s_feat: torch.Size([2, 64, 128, 128])
        # s_att: torch.Size([2, 64, 1, 1])
        s_feat, s_att = self.spatial_att(rgb)
        # c_feat: torch.Size([2, 64, 128, 128])
        # c_att: torch.Size([2, 64, 1, 1])
        c_feat, c_att = self.context_att(dsm)

        b, c, h, w = s_att.size()
        # s_att_split torch.Size([2, 32, 2])
        s_att_split = s_att.view(b, self.r, c // self.r)
        # c_att_split torch.Size([2, 32, 2])
        c_att_split = c_att.view(b, self.r, c // self.r)
        # chl_affinity: torch.Size([2, 32, 32])
        chl_affinity = torch.bmm(s_att_split, c_att_split.permute(0, 2, 1))
        # view chl_affinity: torch.Size([2, 1024])
        chl_affinity = chl_affinity.view(b, -1)
        # sp_mlp_out: torch.Size([2, 64])
        sp_mlp_out = F.relu(self.spatial_mlp(chl_affinity))
        # co_mlp_out: torch.Size([2, 64])
        co_mlp_out = F.relu(self.context_mlp(chl_affinity))
        # re_s_att: torch.Size([2, 64, 1, 1])
        re_s_att = torch.sigmoid(s_att + self.g1 * sp_mlp_out.unsqueeze(-1).unsqueeze(-1))
        # re_c_att: torch.Size([2, 64, 1, 1])
        re_c_att = torch.sigmoid(c_att + self.g2 * co_mlp_out.unsqueeze(-1).unsqueeze(-1))
        # c_feat: torch.Size([2, 64, 128, 128])
        c_feat = torch.mul(c_feat, re_c_att)
        # s_feat: torch.Size([2, 64, 128, 128])
        s_feat = torch.mul(s_feat, re_s_att)
        # F.interpolate 2 c_feat: torch.Size([2, 64, 128, 128])
        c_feat = F.interpolate(c_feat, s_feat.size()[2:], mode='bilinear', align_corners=False)
        # context_head c_feat: torch.Size([2, 64, 128, 128])
        # self.context_head = ConvBNReLU1(dim, dim, 3, stride=1)
        c_feat = self.context_head(c_feat)

        b1, c1, h1, w1 = rgb.shape
        # rgb_flatten: torch.Size([2, 16384, 64])
        rgb_flatten = rgb.reshape(b1, -1, c1)
        # dsm_flatten: torch.Size([2, 16384, 64])
        dsm_flatten = dsm.reshape(b1, -1, c1)

        # rgb_flatten_mamba: torch.Size([2, 16384, 64])
        rgb_flatten_mamba = self.mamba(rgb_flatten)
        # rgb_flatten_mamba_reshape: torch.Size([2, 64, 128, 128])
        rgb_flatten_mamba_reshape = rgb_flatten_mamba.reshape(b1, c1, h1, w1)

        # dsm_flatten_mamba: torch.Size([2, 16384, 64])
        dsm_flatten_mamba = self.mamba(dsm_flatten)
        # dsm_flatten_mamba_reshape: torch.Size([2, 64, 128, 128])
        dsm_flatten_mamba_reshape = dsm_flatten_mamba.reshape(b1, c1, h1, w1)

        # cross_multi1: torch.Size([2, 64, 128, 128])
        cross_multi1 = rgb_flatten_mamba_reshape * c_feat
        # cross_multi2: torch.Size([2, 64, 128, 128])
        cross_multi2 = dsm_flatten_mamba_reshape * s_feat

        # out: torch.Size([2, 64, 128, 128])
        out = cross_multi1 + cross_multi2 + rgb + dsm

        return out

# from torchinfo import summary
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# rgb = torch.randn(2, 64, 128, 128).to(device)
# dsm = torch.randn(2, 64, 128, 128).to(device)
# # input_shape = [(2, 512, 16, 16), (2, 512, 16, 16)]
# model = Mymamba(dim=64, H=128, W=128).to(device)
# print(model)
# summary(model, input_size=input_shape)
# out1 = model(rgb, dsm)
# print('out1.shape', out1.shape)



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
        # print('downsample x1 as x2',x2.shape)
        x2 = self.layer2(x2)
        # print(f"after layer2 x2: {x2.shape}")

        x3 = self.downsample2(x2)
        # print('downsample x2 as x3', x3.shape)
        x3 = self.layer3(x3)
        # print(f"after layer3: {x3.shape}")


        x4 = self.downsample3(x3)
        # print('downsample x3 as x4', x4.shape)
        x4 = self.layer4(x4)
        # print(f"after layer4: {x4.shape}")

        return x1, x2, x3, x4


# from torchinfo import summary
#
# model = Vig_ti_backbone()
# summary(model, input_size=(2, 1, 512, 512))
# x = torch.randn(2, 1, 512, 512)

# print(model)
# print(f"x1 output shape: {x1.shape}")
# print(f"x2 output shape: {x2.shape}")
# print(f"x3 output shape: {x3.shape}")
# print(f"x4 output shape: {x4.shape}")

class ResNet(nn.Module):
    def __init__(self, num_classes=9):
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
# from torchinfo import summary
#
# model = ResNet()
# summary(model, input_size=(2, 3, 512, 512))
# x = torch.randn(2, 3, 512, 512)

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


class uc(nn.Module):
    def __init__(self, in_channels):
        super(uc, self).__init__()
        self.uc = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, in_channels // 2, 1, 1, 0)
        )

    def forward(self, x):
        return self.uc(x)


class HalfConv(nn.Module):
    def __init__(self, in_channels):
        super(HalfConv, self).__init__()
        self.halfconv = nn.Conv2d(in_channels, in_channels // 2, 1, 1, 0)

    def forward(self, x):
        return self.halfconv(x)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        mean_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([mean_out, max_out], dim=1)
        return x * self.sigmoid(self.conv1(out))


class Multimodality(nn.Module):
    def __init__(self, num_classes=8):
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

        self.mymamba1 = Mymamba(dim=64, H=128, W=128)
        self.mymamba2 = Mymamba(dim=128, H=64, W=64)
        self.mymamba3 = Mymamba(dim=256, H=32, W=32)
        self.mymamba4 = Mymamba(dim=512, H=16, W=16)

        self.uc4 = uc(in_channels=512)
        self.uc3 = uc(in_channels=256)
        self.uc2 = uc(in_channels=128)

        self.sa = SpatialAttention()

    def forward(self, rgb, dsm):
        rgb1, rgb2, rgb3, rgb4 = self.resnet18(rgb)
        dsm1, dsm2, dsm3, dsm4 = self.vig(dsm)
        fusion1 = self.mymamba1(rgb1, dsm1)
        fusion2 = self.mymamba2(rgb2, dsm2)
        fusion3 = self.mymamba3(rgb3, dsm3)
        fusion4 = self.mymamba4(rgb4, dsm4)

        rgb_fusion4 = self.uc4(rgb4)
        rgb_fusion4 = rgb_fusion4 * fusion3
        rgb_fusion4 = self.sa(rgb_fusion4)
        # print("rgb_fusion4:", rgb_fusion4.shape)

        rgb_fusion3 = self.uc3(rgb3 + rgb_fusion4)
        rgb_fusion3 = rgb_fusion3 * fusion2
        rgb_fusion3 = self.sa(rgb_fusion3)
        # print("rgb_fusion3:", rgb_fusion3.shape)

        rgb_fusion2 = self.uc2(rgb2 + rgb_fusion3)
        rgb_fusion2 = rgb_fusion2 * fusion1
        rgb_fusion2 = self.sa(rgb_fusion2)
        # print("rgb_fusion2:", rgb_fusion2.shape)

        dsm_fusion4 = self.uc4(dsm4)
        dsm_fusion4 = dsm_fusion4 * fusion3
        dsm_fusion4 = self.sa(dsm_fusion4)
        # print("dsm_fusion4:", dsm_fusion4.shape)

        dsm_fusion3 = self.uc3(dsm3 + dsm_fusion4)
        dsm_fusion3 = dsm_fusion3 * fusion2
        dsm_fusion3 = self.sa(dsm_fusion3)
        # print("rgb_fusion3:", dsm_fusion3.shape)

        dsm_fusion2 = self.uc2(dsm2 + dsm_fusion3)
        dsm_fusion2 = dsm_fusion2 * fusion1
        dsm_fusion2 = self.sa(dsm_fusion2)
        # print("dsm_fusion2:", dsm_fusion2.shape)



        fusion2_up = self.reduce_channel1(fusion2)
        fusion3_up = self.reduce_channel2(fusion3)
        fusion4_up = self.reduce_channel3(fusion4)

        fusion1 = fusion1 + F.interpolate(fusion2_up, scale_factor=2, mode='bilinear', align_corners=True)
        fusion2 = fusion2 + F.interpolate(fusion3_up, scale_factor=2, mode='bilinear', align_corners=True)
        fusion3 = fusion3 + F.interpolate(fusion4_up, scale_factor=2, mode='bilinear', align_corners=True)



        fusion = self.decoder4(fusion4)+fusion3 + rgb_fusion4 + dsm_fusion4
        fusion = self.decoder3(fusion)+fusion2 + rgb_fusion3 + dsm_fusion3
        fusion = self.decoder2(fusion)+fusion1 + rgb_fusion2 + dsm_fusion2
        # fusion: torch.Size([2, 64, 256, 256])
        fusion = self.decoder1(fusion)
        # print('fusion:', fusion.shape)

        # finaldeconv1: torch.Size([2, 32, 512, 512])
        out = self.finaldeconv1(fusion)
        print('finaldeconv1:', out.shape)
        out = self.finalrelu1(out)
        out = self.finalconv2(out)
        out = self.finalrelu2(out)
        out = self.finalconv3(out)
        return out

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# rgb = torch.randn(2,3,512,512).to(device)
# dsm = torch.randn(2,1,512,512).to(device)
# model = Multimodality().to(device)
# out = model(rgb,dsm)
# print(out.shape)


# if __name__ == "__main__":
#
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     rgb = torch.randn(2,3,512,512).to(device)
#     dsm = torch.randn(2,1,512,512).to(device)
#     model = Multimodality().to(device)
#     writer = SummaryWriter(r'D:\MIEFNet-mainZ\MIEFNet-mainZ\model\models\runs\model_visualization')
#
#     # 将模型图添加到 TensorBoard
#     writer.add_graph(model, (rgb,dsm))
#
#     # 关闭记录器
#     writer.close()
#     # out = model(rgb,dsm)
#     # print(out.shape)