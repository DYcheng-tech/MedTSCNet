import numpy as np
import pandas as pd
import torch
import cv2
from torch import nn
import os
import torch.nn.functional as F
import torch.distributed as distributed
from monai.losses.dice import DiceCELoss
import torch

def build_optimizer(model, lr, weight_decay):
    encoder_params = []
    adapter_params = []
    decoder_params = []
    for name,param in model.named_parameters():
        if 'encoder' in name:
            if 'adapter' in name.lower():
                adapter_params.append(param)
            else:
                encoder_params.append(param)
        else:
            decoder_params.append(param)

    optimizer = torch.optim.AdamW([
        {'params': encoder_params, 'lr': lr * 0.1},
        {'params': decoder_params, 'lr': lr},
        {'params': adapter_params, 'lr': lr}
    ], weight_decay=weight_decay)

    return optimizer

class AdaptiveRegionSpecificDice(nn.Module):
    def __init__(self,
                 region_size : int | tuple[int,int],
                 A : float = 0.3,
                 B: float = 0.4,
                 epsilon: float = 1e-6,
                 weights: tuple[float,float] = (0.5,0.5)
                 ):
        super(AdaptiveRegionSpecificDice,self).__init__()
        self.region_size = region_size
        self.epsilon = epsilon
        self.weights = weights
        self.A = A
        self.B = B
        self.dice_ce = DiceCELoss(batch=True)
    def forward(self, pred, gt):
        """
        pred: (B, C, H, W)
        gt: (B, C, H, W)
        """

        if isinstance(self.region_size, int):
            region_size = (self.region_size, self.region_size)
        else:
            region_size = self.region_size

        dice_ce = self.dice_ce(pred, gt)
        
        pred = F.unfold(pred, kernel_size=region_size, stride=region_size) # (B , region_size*C, num_regions)
        gt = F.unfold(gt, kernel_size=region_size, stride=region_size)

        tp = torch.sum(pred * gt, dim=1) # (B, num_regions)
        fp = torch.sum(pred * (1-gt), dim=1)
        fn = torch.sum((1-pred) * gt, dim=1)

        dinominator = (fp + fn + self.epsilon)
        alpha = self.A + self.B*((fp+self.epsilon)/dinominator)
        beta = self.A + self.B*((fn+self.epsilon)/dinominator)

        adaptive_dice = (1-(tp+self.epsilon)/(tp+alpha*fp+beta*fn+self.epsilon))
        adaptive_dice = adaptive_dice.mean()


        loss = self.weights[0]*adaptive_dice + self.weights[1]*dice_ce

        return loss
    

      

def save_on_batch(masks, preds, names, output_dir):
    for mask,pred,name in zip(masks, preds, names):
        mask = mask.squeeze()
        pred = pred.squeeze()
        mask = torch.where(mask >= 0.5, 255, 0).cpu().numpy()
        pred = torch.where(pred >= 0.5, 255, 0).cpu().numpy()
        mask = mask.T
        pred = pred.T
        name_without_ext = os.path.splitext(name)[0]
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        cv2.imwrite(os.path.join(output_dir, name_without_ext + "_pred.jpg"), pred)
        cv2.imwrite(os.path.join(output_dir, name_without_ext + "_gt.jpg"), mask)





def xavier_normal_init(layer):
    if isinstance(layer,(nn.Linear,nn.Conv2d)):
        nn.init.xavier_normal_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)



def reduce_tensor(tensor : torch.Tensor,inplace=False):
    if inplace:
        distributed.all_reduce(tensor, op=distributed.ReduceOp.SUM)
        tensor.div_(distributed.get_world_size())
        return tensor
    else :
        rt = tensor.clone()
        distributed.all_reduce(rt, op=distributed.ReduceOp.SUM)
        rt.div_(distributed.get_world_size())
        
    return rt


# Only main rank call func.
def main_rank_call(rank):
    def decorator(func):
        def wrapper(*args, **kwargs):
            try:
                if distributed.get_rank() == rank :
                    result = func(*args, **kwargs)
                else :
                    return None
            except:
                result = func(*args, **kwargs)
            return result
        return wrapper
    return decorator
