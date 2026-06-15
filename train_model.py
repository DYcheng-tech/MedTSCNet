# -*- coding: utf-8 -*-
import torch.optim
import os
import numpy as np
import random
from torch.backends import cudnn
from module import (
                    TrainTransform,
                    ValtTransform, 
                    CXRDataset,
                    CXRDataLoader,
                    create_logger,
                    Trainer,
                    parse_args,
                    build_optimizer,
                    AdaptiveRegionSpecificDice,
                    Args
                    )

import torch.multiprocessing as multiprocessing
import torch.distributed as distributed     
import sys
from torch.utils.data.distributed import DistributedSampler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchmetrics import Dice,MetricCollection,Accuracy
from torchmetrics.classification import BinaryJaccardIndex
import inspect
from monai.losses.dice import DiceLoss
from models import get_model
def set_random_state(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % 2**32 + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    torch.cuda.manual_seed(worker_seed)
    torch.cuda.manual_seed_all(worker_seed)

def main(rank,world_size,args):
    seed = args.seed + rank
    set_random_state(seed)
    device = torch.device(f"cuda:{rank%world_size}" if torch.cuda.is_available() else "cpu")
    distributed.init_process_group(backend="nccl",world_size=world_size,rank=rank,device_id=device)
    torch.cuda.set_device(device)

    # Load train and val data
    train_tf = TrainTransform(output_size=args.image_size,rand_state=seed)
    val_tf   = ValtTransform(output_size=args.image_size)

    # Dataset
    train_dataset = CXRDataset(os.path.join(args.dataset_dir,args.dataset_name),\
                                transform=train_tf,image_size=args.image_size,split="train",tokenizer=args.bert_type)
    val_dataset = CXRDataset(os.path.join(args.dataset_dir,args.dataset_name), \
                             transform=val_tf, image_size=args.image_size,split="val",tokenizer=args.bert_type)

    # Sampler
    train_sampler = DistributedSampler(train_dataset,world_size,rank,shuffle=True,seed = args.seed)
    val_sampler =  DistributedSampler(val_dataset,world_size,rank,shuffle=False,seed = args.seed)

    per_rank_batch_size = args.batch_size // world_size
    # Dataloader
    train_loader = CXRDataLoader(train_dataset,
                              batch_size=per_rank_batch_size,
                              sampler = train_sampler,
                              pin_memory=True,
                              num_workers=args.num_workers,
                              woker_init_fn=worker_init_fn,
                              )

    val_loader = CXRDataLoader(val_dataset,
                            batch_size=args.batch_size,
                            sampler = val_sampler,
                            pin_memory=True,
                            num_workers=args.num_workers,
                            drop_last=False,
                            )
    
    

    # Model                
    model = get_model(args)
    model = model.cuda()
    logger = create_logger(args.save_dir,dist_rank=rank,name=model.__class__.__name__)
        
    # Optimization
    optimizer = build_optimizer(model,args.lr,args.weight_decay) 
    if args.n_gpu > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )

    lr_scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3,min_lr=1e-6)
    criterion = DiceLoss(batch=True,sigmoid=True).cuda()
    
    metrics = MetricCollection({
                'Dice':Dice(),
                'Acc':Accuracy(task="binary"),
                'IoU':BinaryJaccardIndex(),
               }).cuda()
    
    
    trainer = Trainer(
                    model,
                    args,
                    criterion=criterion,
                    optimizer= optimizer,
                    metrics=metrics,
                    lr_scheduler= lr_scheduler,
                    logger= logger,
                    train_loader = train_loader,
                    val_loader = val_loader,
                    main_rank = args.main_rank,
                    moniter=args.moniter,
                    )
    parameters = inspect.signature(trainer.train).parameters
    kwargs = {name: getattr(args, name) for name in parameters if name not in ['args','kwargs','self']}
    trainer.train(args,**kwargs)
    distributed.destroy_process_group()

if __name__ == '__main__':
    import hashlib
    deterministic = True
    if not deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    args : Args = parse_args() 

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    try:
        multiprocessing.spawn(main,(args.n_gpu,args),nprocs=args.n_gpu,join=True)
    except KeyboardInterrupt:
        print("Main process interrupted. Terminating all processes.")
        sys.exit(0)
