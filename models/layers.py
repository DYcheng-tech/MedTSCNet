import torch
import torch.nn as nn
from einops import rearrange, repeat
import math
from monai.networks.blocks.unetr_block import UnetrUpBlock
from transformers.models.convnextv2.modeling_convnextv2 import ConvNextV2GRN
import copy
import torch
import torch.nn.functional as F
from typing import Literal,Optional
from functools import partial
class PositionalEncoding(nn.Module):

    def __init__(self, d_model:int, dropout=0, max_len:int=5000) -> None:

        super(PositionalEncoding, self).__init__()
        
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1) 
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term) 
        pe[:, 1::2] = torch.cos(position * div_term) 
        pe = pe.unsqueeze(0)  # size=(1, L, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):

        #  output = word_embedding + positional_embedding
        x = x + self.pe[:, :x.size(1)]  # size = [batch, L, d_model]
        return self.dropout(x)  # size = [batch, L, d_model] #size = [batch, L, d_model]

class DecoderLayer(nn.Module):

    def __init__(self, in_channels : int,square_kernel_size,band_kernel_size, r : int = 4):

        super(DecoderLayer, self).__init__()

        self.in_channels = in_channels

        self.rfa = RFAModule(in_channels,square_kernel_size,band_kernel_size,r)

    def forward(self,x : torch.Tensor, *args,**kwargs):

        '''
        x:[B C H W]
        '''

        


        vis = self.rfa(x)
        return vis

class  GuideDecoderLayer(DecoderLayer):

    def __init__(
                 self, 
                 in_channels : int,
                 square_kernel_size=3,
                 band_kernel_size=11,
                 r : int = 4, 
                 txt_dim : int = 768
                 ):

        super(GuideDecoderLayer, self).__init__(in_channels,square_kernel_size,band_kernel_size,r)

        self.guide_atten = GuideAttn(in_channels=in_channels)
        self.txt_embed = nn.Sequential(nn.Linear(txt_dim,in_channels), nn.LayerNorm(in_channels),nn.GELU())


    def forward(self,x : torch.Tensor, txt: Optional[torch.Tensor] = None):

        '''
        x:[B C H W]
        txt:[B L D]
        '''

        txt = self.txt_embed(txt)

        x,_,_ = self.guide_atten(x,txt) 

        vis = self.rfa(x) + x
        return vis


class RFAModule(nn.Module):
    def __init__(self,channels:int,square_kernel_size,band_kernel_size,r : int = 4):
        super(RFAModule, self).__init__()
        self.conv = DWConv2d(in_channels=channels,
                             square_kernel_size=square_kernel_size,
                             band_kernel_size=band_kernel_size,
                             branch_ratio=0.25)

        self.mlp = ConvMlp(channels,
                           channels*r,
                           channels,
                           nn.GELU,
                           partial(LayerNorm,
                                   data_format='channels_first')
                            )

    def forward(self,x):
        skip = x
        x = self.conv(x)
        x = self.mlp(x)
        x = x + skip

        return x

class PatchEmbedding(nn.Module):
    r'''
        Flaten the spatial dimension, add positional encoding.
    '''
    def __init__(self,embed_dim:int):

        super(PatchEmbedding, self).__init__()

        self.embed_dim = embed_dim
        self.vis_pos = PositionalEncoding(embed_dim)
        self.ln = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor):
        '''
        x: [B, C, H, W]
        '''
        B, C, H, W = x.shape
        x = rearrange(x,'b c h w -> b (h w) c')  # [B, H*W, C]
        x = self.vis_pos(x)
        x = self.ln(x)
        return x


class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format : Literal["channels_last", "channels_first"] = "channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            x = x.permute(0, 2, 3, 1)
            x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
            x = x.permute(0, 3, 1, 2).contiguous()
            return x
        
class GuideAttn(nn.Module):
    def __init__(self,in_channels:int, r = 2):
        super(GuideAttn, self).__init__()
        t = int(abs(math.log2(in_channels)+1)//2)
        k = t if t % 2 else t+1
        self.channel_mlp = nn.Conv1d(1,1,kernel_size=k,padding=k//2)
        self.c_txt_proj = nn.Sequential(nn.Linear(in_channels,in_channels//r),nn.ReLU(),nn.Linear(in_channels//r,in_channels))
        self.s_txt_proj = nn.Sequential(nn.Linear(in_channels,in_channels//r),nn.ReLU(),nn.Linear(in_channels//r,in_channels))
        self.patch_embed = PatchEmbedding(in_channels)

        self.linear = nn.ModuleList([nn.Linear(in_channels,in_channels) for _ in range(2)])
        self.layernorm = LayerNorm(in_channels)

        

    def forward(self,vis : torch.Tensor,txt : torch.Tensor):
        """
            vis : [B C H W]
            txt : [B L C]
        """
        # channel attention
        B,C,H,W = vis.shape
        vis = self.patch_embed(vis)
        c_txt = self.c_txt_proj(txt)
        c_txt = c_txt[:,0].unsqueeze(1)
        mean_pooled_cvis = vis.mean(dim=1, keepdim=True) # B 1 C
        max_pooled_cvis = vis.max(dim=1, keepdim=True)[0]   # B 1 C
        
        input_for_mlp = (mean_pooled_cvis + c_txt)
        c_attan_mean = self.channel_mlp(input_for_mlp) 
        input_for_mlp = (max_pooled_cvis + c_txt)
        c_attan_max = self.channel_mlp(input_for_mlp)
        
        c_attan = torch.sigmoid(c_attan_mean + c_attan_max)  # [B,1,C]
        vis = vis * c_attan
        
        # spatial attention
        s_txt = self.s_txt_proj(txt)
        q = self.linear[0](vis)
        k = self.linear[1](s_txt)
        s_attn_matrix = q @ k.transpose(1,2) / math.sqrt(k.shape[-1]) # B N L
        s_attn = s_attn_matrix.mean(dim=-1,keepdim=True) + s_attn_matrix.max(dim=-1,keepdim=True)[0]  # B N 1
        s_attn = F.softmax(s_attn,dim=1)  # B N 1
        vis = vis * s_attn
        vis = self.layernorm(vis)
        return rearrange(vis,'b (h w) c -> b c h w',h=H).contiguous(),s_attn_matrix,c_attan

class DWConv2d(nn.Module):
    """ Depthweise convolution
    """
    def __init__(self, in_channels, square_kernel_size=3, band_kernel_size=11, branch_ratio=0.125):
        super().__init__()
        
        gc = int(in_channels * branch_ratio) # channel numbers of a convolution branch
        self.linear = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.dwconv_hw = nn.Conv2d(gc, gc, square_kernel_size, padding=square_kernel_size//2, groups=gc)
        self.dwconv_w = nn.Conv2d(gc, gc, kernel_size=(1, band_kernel_size), padding=(0, band_kernel_size//2), groups=gc)
        self.dwconv_h = nn.Conv2d(gc, gc, kernel_size=(band_kernel_size, 1), padding=(band_kernel_size//2, 0), groups=gc)
        self.split_indexes = (in_channels - 3 * gc, gc, gc, gc)
        
    def forward(self, x):
        x = self.linear(x)
        x_id, x_hw, x_w, x_h = torch.split(x, self.split_indexes, dim=1)
        return torch.cat(
            (x_id, self.dwconv_hw(x_hw), self.dwconv_w(x_w), self.dwconv_h(x_h)), 
            dim=1,
        ).contiguous()
    
class ConvMlp(nn.Module):
    """ MLP using 1x1 convs that keeps spatial dims
    copied from timm: https://github.com/huggingface/pytorch-image-models/blob/v0.6.11/timm/models/layers/mlp.py
    """
    def __init__(
            self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU,
            norm_layer=None, bias=True, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Conv2d(in_features, hidden_features, kernel_size=1, bias=bias)
        self.norm = norm_layer(hidden_features) if norm_layer else nn.Identity()
        self.act = act_layer()
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Conv2d(hidden_features, out_features, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.fc1(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x

