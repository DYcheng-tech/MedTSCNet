from monai.networks.blocks.unetr_block import UnetrUpBlock
import torch.nn as nn
from .layers import LayerNorm,DecoderLayer
import torch
    
class Decoder(nn.Module):

    def __init__(self,in_channels, out_channels, decoder : DecoderLayer) -> None:

        super().__init__()

        self.layer = decoder
        self.upsample = UnetrUpBlock(2,in_channels,out_channels,3,2,norm_name='BATCH',res_block=True)
        self.ln = LayerNorm(in_channels,data_format="channels_first")

    
    def forward(self, vis, skip_vis, txt = None):

        vis = self.layer(vis,txt)
        vis = self.ln(vis)
        output = self.upsample(vis,skip_vis)
        return output





