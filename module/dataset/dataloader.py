from torch.utils.data import DataLoader
import torch

class CXRDataLoader(DataLoader):
    def __init__(
                    self, 
                    dataset,
                    batch_size,sampler=None,
                    shuffle=False, 
                    num_workers=0, 
                    pin_memory=True,
                    drop_last=True,
                    woker_init_fn=None,
                 ):
        kwargs = {
                    'batch_size': batch_size,
                    'shuffle': shuffle if sampler is None else None,
                     'num_workers': num_workers,
                     'pin_memory': pin_memory,
                     'collate_fn': self.collate_fn,
                     'sampler' : sampler,
                     'prefetch_factor': batch_size // num_workers * 2 if num_workers > 0 else None,
                     'persistent_workers':True if num_workers > 0 else False,
                     'drop_last': drop_last,
                     'worker_init_fn': woker_init_fn,
                }
        
        super().__init__(dataset, **kwargs)
        self.tokenizer = dataset.tokenizer

    def collate_fn(self,samples):
        images,texts,gts, filenames = zip(*samples)
        encoded = self.tokenizer(texts, padding=True, truncation=True, return_tensors='pt',max_length=512)
        images = torch.stack(images,dim=0)
        gts = torch.stack(gts,dim=0)
        return images, encoded, gts, filenames

