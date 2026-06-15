from types import SimpleNamespace
import torch
from monai.losses.dice import DiceCELoss
from module import CXRDataset,TrainTransform,ValtTransform,CXRDataLoader,parse_args
from models import get_model
from colorama import Fore, Style
import numpy as  np
from thop import profile
import tqdm
import copy
args = parse_args()

tf = ValtTransform(224)
dataset = CXRDataset("/home/cdy/MosMedData/",tokenizer = args.bert_type,transform=tf,split="train")
loader = CXRDataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True, drop_last=True)


model = get_model(args)

def requires_grad(module):
    return any(p.requires_grad for p in module.parameters())
def print_model_tree(module, name="model", prefix="", is_last=True, is_root=True):
    """
    Recursively prints the model's architecture and parameters.
    trainable parameters are shown in red, non-trainable in green.
    """
    params = sum(p.numel() for p in module.parameters())
    trainable = requires_grad(module)
    
    color = Fore.RED if trainable else Fore.GREEN

    if is_root:
        print(color + f"{name} ({module.__class__.__name__})" + 
              Fore.YELLOW + f" [Params: {params:,}]" + Style.RESET_ALL)
    else:
        branch = "└── " if is_last else "├── "
        print(prefix + branch + color + 
              f"{name} ({module.__class__.__name__})" + 
              Fore.YELLOW + f" [Params: {params:,}]" + Style.RESET_ALL)
    
    if not is_root:
        prefix += "    " if is_last else "│   "
    
    children = list(module.named_children())
    for i, (child_name, child_module) in enumerate(children):
        is_last_child = (i == len(children) - 1)
        print_model_tree(
            module=child_module,
            name=child_name,
            prefix=prefix,
            is_last=is_last_child,
            is_root=False
        )


def check_model_backward(model, dataloader):
    model = model.cuda()
    

    images, texts, gts, filenames = next(iter(dataloader))
    images, gts = images.cuda(), gts.cuda()
    for k in texts.keys():
        texts[k] = texts[k].cuda()
    

    pred = model(images, texts)
    
    loss_fn = DiceCELoss(sigmoid=True,batch=True)
    loss = loss_fn(pred, gts.float())
    print(f"Loss: {loss.item()}")
    
    loss.backward()
    

    for name, param in model.named_parameters():
        if param.grad is None and param.requires_grad:
            print(f"Warning: {name} has no gradient (requires_grad={param.requires_grad})")

    

print_model_tree(model)

check_model_backward(model,loader)
num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total number of trainable parameters:{num_trainable}")