# -*- coding: utf-8 -*-
import os
from torch.backends import cudnn
from module import ValtTransform, CXRDataset,CXRDataLoader,create_logger
from monai.losses.dice import DiceCELoss
from module.trainer import Trainer

from module.args import parse_args
from torch.utils.data import SequentialSampler
from torchmetrics import MetricCollection,Dice
from torchmetrics.classification import BinaryAccuracy,BinaryJaccardIndex,Recall,Precision
from models import get_model
def main(args):
    # Load train and val data
    # Dataset
    trans = ValtTransform(args.image_size)
    root_path = os.path.join(args.dataset_dir,args.dataset_name)
    val_dataset = CXRDataset(
                    directory=root_path,
                    tokenizer=args.bert_type,
                    transform=trans,
                    split='test',
                    image_size=args.image_size)
    
    sampler = SequentialSampler(val_dataset)
    test_loader = CXRDataLoader(val_dataset,
                            batch_size=args.batch_size,
                            pin_memory=True,
                            num_workers=args.num_workers,
                            shuffle=False,
                            sampler=sampler,
                            drop_last=False
                            )
    
    model = get_model(args)
    model = model.cuda()
    model_name = model.__class__.__name__
    criterion = DiceCELoss()


    logger = create_logger(args.save_dir,name=model.__class__.__name__)
    

    metrics = MetricCollection({
                                'Dice':Dice(),
                                'Acc':BinaryAccuracy(),
                                'IoU':BinaryJaccardIndex(),
                                'Recall':Recall(task="binary"),
                                'Precision':Precision(task="binary")
                                })
    metrics = metrics.cuda()
    trainer = Trainer(model,
                      args,
                    criterion=criterion,
                    metrics=metrics,
                    logger= logger,
                    test_loader= test_loader,
                    main_rank = args.main_rank,
                    )
    trainer.load_checkpoint(os.path.join(args.save_dir,args.dataset_name,model_name,"best_model.pth"))
    log = trainer.validate(mode="test",visualize=False)
    print(log)

if __name__ == '__main__':
    deterministic = True
    if not deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    args = parse_args()

    main(args)
