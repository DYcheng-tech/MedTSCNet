#
import torch.nn as nn
from transformers.models.convnextv2.modeling_convnextv2 import ConvNextV2Model
from transformers.pytorch_utils import apply_chunking_to_forward
from transformers.models.bert.modeling_bert import BertModel
from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask_for_sdpa
from typing import Optional
from functools import partial
from einops import rearrange
import torch
import types
import ast
import bisect
from itertools import accumulate, zip_longest

class VisualWrapper(nn.Module):
    def __init__(self, layer,adapter):
        super().__init__()
        self.layer = layer
        self.adapter = adapter
        
    def forward(self, features: torch.FloatTensor,*args,**kwargs) -> torch.Tensor:
        if self.adapter is not None:
            features = self.adapter.forward_visual(features, *args,**kwargs)
        return self.layer(features)
    
class TextWrapper(nn.Module):
    def __init__(self, layer,adapter):
        super().__init__()
        self.layer = layer
        self.adapter = adapter
    def forward(self, hidden_states: torch.Tensor, *args,**kwargs) -> torch.Tensor:
        if self.adapter is not None:
            hidden_states = self.adapter.forward_text(hidden_states)
        return self.layer(hidden_states,*args,**kwargs)




class VLModel(nn.Module):

    def __init__(self, args):
        super().__init__()
        self.visual_backbone = ConvNextV2Model.from_pretrained(args.vision_type,
                                                 local_files_only=True)
        self.text_backbone = BertModel.from_pretrained(args.bert_type, local_files_only=True)
        self.visual_config = self.visual_backbone.config
        self.text_config = self.text_backbone.config
        
        # Parse Adapter Layers
        try:
            visual_adapter_idxs = set([i-1 for i in ast.literal_eval(args.vis_adapter_layers)])
            text_adapter_idxs = set([i-1 for i in ast.literal_eval(args.text_adapter_layers)])
        except:
            visual_adapter_idxs, text_adapter_idxs = set(), set()
        assert len(visual_adapter_idxs) == len(text_adapter_idxs),     \
        "The number of adapter layers for visual and text must be the same"



        for param in self.text_backbone.parameters():
            param.requires_grad = False
            
        for param in self.visual_backbone.layernorm.parameters():
            param.requires_grad = False
            
        visual_stages = self.visual_backbone.encoder.stages
        self.planes = self.visual_backbone.config.hidden_sizes

        self.text_embedding = self.text_backbone.embeddings
        
        self.text_layers = self.text_backbone.encoder.layer
        self.adapters = nn.ModuleList()
        i=0
        for n,stage in enumerate(visual_stages):
            for j,layer in enumerate(stage.layers):
                if i in visual_adapter_idxs:
                    adapter = MultimodalAdapter(self.planes[n],\
                        self.text_config.hidden_size,self.planes[n]//2)
                    self.adapters.append(adapter)
                    stage.layers[j] = VisualWrapper(layer,adapter)
                i += 1

        index = 0
        for i,layer in enumerate(self.text_layers):
            if i in text_adapter_idxs:
                self.text_layers[i] = TextWrapper(layer,self.adapters[index])
                index +=1
            


                
    def forward(self, image, input_ids, attention_mask, token_type_ids=None):
        features = self.visual_backbone(image,output_hidden_states=True).hidden_states
        features = features[1:]
        state = self.text_backbone(input_ids,attention_mask,token_type_ids,output_hidden_states=False).last_hidden_state
        return features,state
        
        
        

class MultimodalAdapter(nn.Module):

    def __init__(self, planes, channels, hidden_size):
        super().__init__()

        self.vproj = nn.Linear(planes, hidden_size)
        self.tproj = nn.Linear(channels, hidden_size)
        self.share = nn.Linear(hidden_size, hidden_size)
        self.vup = nn.Linear(hidden_size, planes)
        self.tup = nn.Linear(hidden_size, channels)
        self.gelu = nn.GELU()

    def forward(self, visual: torch.Tensor, text: torch.Tensor):

        x = self.forward_visual(visual)
        t = self.forward_text(text)

        return x, t

    def forward_text(self, text: torch.Tensor):
        t = text[:, 0, :]
        t = self.gelu(self.tproj(t))
        t = self.gelu(self.share(t))
        t = self.tup(t)
        text = text.clone()
        text[:, 0, :] = t
        return text

    def forward_visual(self, visual: torch.Tensor):
        x = visual.mean((-1, -2))
        x = self.gelu(self.vproj(x))
        x = self.gelu(self.share(x))
        x = self.vup(x)
        x = rearrange(x, "b c -> b c 1 1")
        x = visual + x
        return x
