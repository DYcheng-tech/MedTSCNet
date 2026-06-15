import torch
import tqdm
from abc import abstractmethod
from module import reduce_tensor,main_rank_call
import os
from module import save_on_batch
from typing import Literal
from torch.nn.parallel import DistributedDataParallel
from torch.amp import GradScaler,autocast
import torch.distributed as dist
from typing import Optional

class BaseTrainer():


    best_epoch = 0
    start_epoch = 0
    def __init__(
            self,
            model,
            args,
            logger,
            criterion : dict,
            metrics : Optional[dict] = None,
            moniter : Optional[str] = None,
            optimizer : Optional[torch.optim.Optimizer] = None,
            lr_scheduler : Optional[torch.optim.lr_scheduler.LRScheduler] = None,
            train_loader : Optional[torch.utils.data.DataLoader] = None,
            val_loader : Optional[torch.utils.data.DataLoader] = None,
            test_loader : Optional[torch.utils.data.DataLoader] = None,
            main_rank=0,
            ):
        self.scaler = GradScaler(device="cuda",enabled=args.amp,init_scale=1024)
        self.model = model
        self.is_ddp_model = isinstance(self.model,DistributedDataParallel)
        self.device = torch.cuda.current_device()
        self.model_name = self.model.module.__class__.__name__ if self.is_ddp_model else self.model.__class__.__name__
        # DDP
        try : 
            self.rank = torch.distributed.get_rank()
        except : 
            self.rank = 0
        self.main_rank = main_rank
        # dataloaders
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        # optimization
        self.epochs = 0
        self.criterion = criterion
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        # logging
        self.logger = logger
        self.train_metrics = metrics
        if val_loader is not None:
            self.val_metrics = metrics
        if test_loader is not None:
            self.test_metrics = metrics
        if moniter is not None and (metrics is None or moniter not in metrics):
            raise ValueError("Moniter must be in metrics.")
        else:
            self.moniter = moniter
        self.best_metric={name : 0.0 for name in metrics} if metrics is not None else {}


    def log_info(self,info):
        self.logger.info(info)

    @abstractmethod
    def train_epoch(self, epoch):
        raise NotImplementedError
    
    @abstractmethod
    def validate(self, mode):
        raise NotImplementedError
    
    def _synchronize_data(self, log: dict):
        """
        Synchronize all logged data.
        """
        keys = list(log.keys())
        values = torch.Tensor(list(log.values())).to(self.device)
        values = reduce_tensor(values)
        log.update({k: v.item() for k, v in zip(keys, values)})
        return log
    
    def gather_tensor(self, tensor):

        gather = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(gather, tensor)  
        return torch.cat(gather, dim=0)  

    def _is_better(self, metric, best_metric):

        return metric > best_metric
    
    def train(self,args,epochs,save_frequency=5,early_stopping_patience=50,reseume=None):
        # early stopping
        self.epochs = epochs
        early_stopping_count = 0
        start_epoch = 1
        if reseume:
            start_epoch = self.load_checkpoint(os.path.join(args.save_dir,args.dataset_name,"checkpoint.pth"))
        for epoch in range(start_epoch,epochs+1):
            # Train
            results = self.train_epoch(epoch)
            log = {'epoch': epoch}
            log.update(results)
            # Validate
            if self.val_loader is not None:
                val_results = self.validate("val")
                log.update(val_results)
            if self.test_loader is not None:
                test_results = self.validate("test")
                log.update(test_results)
            self.lr_scheduler.step(log[f"val_{self.moniter}"])            
            log = self._synchronize_data(log)

            # Log the results of the current epoch
            for key,value in log.items():
                self.log_info(f"{key:15s}: {value:.4g}")
            # Is performance improved?
            best = self._is_better(log[f"val_{self.moniter}"], self.best_metric[self.moniter])
            # save checkpoint
            # if epoch % save_frequency == 0 :
            #     self.save_checkpoint(args.save_path,epoch)
            # Save best checkpoint and record best metric
            if best:
                for key in self.best_metric.keys():
                    self.best_metric[key] = log[f"val_{key}"]
                self.best_epoch = epoch
                save_path = os.path.join(args.save_dir,args.dataset_name,self.model_name)
                self.save_checkpoint(save_path, epoch, True)
                early_stopping_count = 0
            else:
                early_stopping_count += 1
            if early_stopping_count > early_stopping_patience:
                self.log_info('Early stopping at epoch: {}'.format(epoch))
                break
            # Log best metric and epoch
            for key in self.best_metric.keys():
                self.log_info(f"best {key:9s} : {self.best_metric[key]:.4g}")
            self.log_info(f"best epoch : {self.best_epoch}")
        
        return self.best_metric
    
    def _save_checkpoint(self, save_dir, epoch, weight_only=False):
        os.makedirs(save_dir, exist_ok=True)
        model = self.model.module if self.is_ddp_model else self.model
        state = model.state_dict()
        
        keys_to_delete = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                keys_to_delete.append(name)
                
        for key in keys_to_delete:
            if key in state:
                del state[key]
            
        checkpoint = {
            'epoch': epoch,
            'model': self.model_name,
            'state_dict': state,
            'best_metric': self.best_metric,
            'best_epoch': self.best_epoch
        }
        
        if weight_only:
            best_filename = os.path.join(save_dir,"best_model.pth")
            print(f'Saving current best model: {best_filename}')
            torch.save(checkpoint, best_filename)
            return
        
        checkpoint.update({
            'optimizer': self.optimizer.state_dict()
        })

        filename = os.path.join(save_dir,'checkpoint.pth')
        print(f'Saving checkpoint: {filename}')
        torch.save(checkpoint,filename)
        
    @property
    def save_checkpoint(self):
        return main_rank_call(self.main_rank)(self._save_checkpoint)
    
    def load_checkpoint(self,checkpoint_path):
        self.log_info(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path,weights_only=False)
        epoch = checkpoint["epoch"]
        if self.optimizer is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.best_epoch = checkpoint["best_epoch"]
        self.best_metric = checkpoint["best_metric"]
        state_dict = checkpoint["state_dict"]
        if self.is_ddp_model:
            self.model.module.load_state_dict(state_dict,strict=False)
        else:
            self.model.load_state_dict(state_dict,strict=False)
        return epoch


class Trainer(BaseTrainer):

    def train_epoch(self, epoch):
        epoch_loss = 0
        epoch_sample = len(self.train_loader.sampler)
        self.model.train()
        pbar = tqdm.tqdm(range(0,epoch_sample),
                         desc=f"[Training:{epoch}/{self.epochs}]",
                         unit="img",
                         ncols=70,
                         position=self.rank,
                         mininterval=0.5)

        for i,sample in enumerate(self.train_loader):
            # Data
            images,texts,masks, filenames = sample
            n_sample = len(masks)
            images = images.cuda()
            masks = masks.cuda()
            for key in texts:
                texts[key] = texts[key].cuda()
            
            # Forward pass
            with autocast(enabled=self.scaler.is_enabled(),
                        device_type="cuda",
                        ):
                preds = self.model(images,texts)
                loss = self.criterion(preds, masks.float())

    
            # Backward pass
            self.optimizer.zero_grad()
            loss = reduce_tensor(loss,inplace=True)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Metric
            epoch_loss += loss.item()*n_sample
            self.train_metrics.update(preds.sigmoid(),masks)
            pbar.update(n_sample)
        
        pbar.close()
        
        # Compute metrics
        loss = epoch_loss / epoch_sample
        log = {"loss" : loss,"lr" : self.optimizer.param_groups[-1]['lr']}
        result = self.train_metrics.compute()
        self.train_metrics.reset()
        result = {f"train_{key}":value.item() for key,value in result.items()}
        log.update(result)
        return log
    
    def validate(self,mode=Literal["val","test"],visualize=False):
        # Data loader
        dataloader = getattr(self,f"{mode}_loader")
        epoch_sample = len(dataloader.sampler)
        
        self.model.eval()
        pbar = tqdm.tqdm(range(0,epoch_sample),
                         desc=f"[Validating]",
                         unit="img",
                         ncols=70,
                         position=self.rank,
                         mininterval=0.5)
        
        for i, sample in enumerate(dataloader):
            # Data
            image,texts,masks, filenames = sample
            n_sample = len(masks)
            masks = masks.cuda() 
            image = image.cuda()
            for key in texts:
                texts[key] = texts[key].cuda()
            
            # Forward pass
            with torch.no_grad(),autocast(
                        enabled=self.scaler.is_enabled(),
                        device_type="cuda",
                        ):
                preds = self.model(image,texts)

            
            # Metric
            getattr(self,f"{mode}_metrics").update(preds.sigmoid(),masks)
            if mode =="test" and visualize is True:
                save_on_batch(masks,preds, filenames, "./vis")
            pbar.update(n_sample)

        pbar.close()
        # Compute metrics
        log = getattr(self,f"{mode}_metrics").compute()
        getattr(self,f"{mode}_metrics").reset()
        log = {f"{mode}_{key}":value.item() for key,value in log.items()}
        return log

    
