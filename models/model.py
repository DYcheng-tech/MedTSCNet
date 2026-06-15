import torch
import torch.nn as nn
from einops import rearrange, repeat
from .decoder import Decoder
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.upsample import SubpixelUpsample
from .encoder import VLModel
from .layers import PatchEmbedding,DecoderLayer,GuideDecoderLayer




class MedSeg(nn.Module):
    """
        Medical segmentation model without text guidance.
    """
    def __init__(self, args):

        super(MedSeg, self).__init__()
        vision_type = args.vision_type
        self.visual_encoder = VLModel(vision_type)
        

        self.spatial_dim = [7,14,28,56]    # 224*224
        self.hidden_sizes = self.visual_encoder.model.config.hidden_size

        self.decoder16 = Decoder(self.hidden_sizes[0],self.hidden_sizes[1],DecoderLayer)
        self.decoder8 = Decoder(self.hidden_sizes[1],self.hidden_sizes[2],DecoderLayer)
        self.decoder4 = Decoder(self.hidden_sizes[2],self.hidden_sizes[3],DecoderLayer)
        self.decoder1 = SubpixelUpsample(2,self.hidden_sizes[3],24,4)
        self.out = UnetOutBlock(2, in_channels=24, out_channels=1)

    def forward(self, image, *args,**kwargs):
        # txt : Ensure consistent function interface.
        image_features, pooled_image_feature = self.visual_encoder(image)
        image_features = image_features[1:] 

        os32 = image_features[3]
        os16,h16 = self.decoder16(os32,image_features[2])
        os8,h8 = self.decoder8(os16,image_features[1])
        os4,h4 = self.decoder4(os8,image_features[0])
        os1 = self.decoder1(os4)

        hidden_states = [h16,h8,h4]
        out = self.out(os1).sigmoid()
        return out,hidden_states


class MedTSCNet(nn.Module):

    def __init__(self, args):

        super(MedTSCNet, self).__init__()
        self.encoder = VLModel(args)
        

        self.hidden_sizes = self.encoder.planes

        self.decoder1 = SubpixelUpsample(2, self.hidden_sizes[0], 24, 4)
        self.decoder4 = Decoder(
                                self.hidden_sizes[1],
                                self.hidden_sizes[0],
                                GuideDecoderLayer(self.hidden_sizes[1],
                                                  band_kernel_size=21,
                                                  r=4))
        self.decoder8 = Decoder(
                                self.hidden_sizes[2],
                                self.hidden_sizes[1],
                                GuideDecoderLayer(self.hidden_sizes[2],
                                                  band_kernel_size=11,
                                                  r=4))
        self.decoder16 = Decoder(
                                self.hidden_sizes[3],
                                self.hidden_sizes[2],
                                GuideDecoderLayer(self.hidden_sizes[3],
                                                  band_kernel_size=7,
                                                  r=3))
        self.out = UnetOutBlock(2, in_channels=24, out_channels=1)

    def cuda(self, devices = None):
        super().cuda(devices)
        self.encoder.cuda()
        return self
    
    def forward(self, image, txt):
        B = image.shape[0]
        image_features,txt_features  = self.encoder(image, **txt)

        os32 = image_features[3]
        os16 = self.decoder16(os32, image_features[2], txt_features)
        os8 = self.decoder8(os16, image_features[1], txt_features)
        os4 = self.decoder4(os8, image_features[0], txt_features)
        os1 = self.decoder1(os4)
        out = self.out(os1)
        last_hidden_states = [os32.mean((-1,-2)),txt_features.mean(1)]
        return out

        
def get_model(args):
    model = MedTSCNet(args)
    return model