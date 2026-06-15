import torch
from monai.transforms import (Compose, NormalizeIntensityd,RandZoomd,
                              Resized, ToTensord, EnsureChannelFirstd,LoadImaged,RandGibbsNoised,
                              RandGaussianNoised,RandSpatialCropd,Resized,CenterSpatialCropd,RandRotated,MapTransform,RandomizableTransform)

import re
import random

class TrainTransform():
    def __init__(self, output_size,rand_state = None):
        self.output_size = [output_size,output_size]
        self.transform  = Compose([
                ShuffleOrgansd(["text"]),
                # RemoveTextd(["text"],0.1),
                LoadImaged(["image","mask"], reader='PILReader'),
                EnsureChannelFirstd(["image","mask"]),
                RandGaussianNoised(["image"], prob=0.2,std=0.1),
                RandGibbsNoised(["image"], prob=0.2,alpha=[0.8,1.0]),
                RandRotated(['image','mask'], prob=0.5, range_x=0.3, range_y=0.3, mode=["bicubic",'nearest']),
                RandZoomd(['image','mask'],prob=0.5, min_zoom=0.8, max_zoom=1.2, mode=["bicubic",'nearest']),
                RandSpatialCropd(["image","mask"],roi_size=384,random_center=True),
                Resized(["image","mask"],spatial_size=self.output_size,mode=['bicubic','nearest']),
                NormalizeIntensityd(["image"],channel_wise=True),
                ToTensord(["image","mask"]),
            ])
        self.transform.set_random_state(rand_state)
            
    def __call__(self,  sample):
        sample = self.transform(sample)

        image = sample["image"]
        if image.shape[0] == 1:
            image = image.repeat(3,1,1)
            
        label = sample["mask"]

        if label.shape[0] == 3:
            label = label[0].unsqueeze(0)
        
        
        label = torch.where(label > 0, torch.tensor(1), torch.tensor(0))
        label = label.to(torch.long)
        sample.update({"image":image,"mask":label})
        return sample



class ValtTransform():
    def __init__(self, output_size):
        self.output_size = [output_size,output_size] if type(output_size) == int else output_size
        self.transform  = Compose([
                # RemoveTextd(["text"],1),
                LoadImaged(["image","mask"], reader='PILReader'),
                EnsureChannelFirstd(["image","mask"]),
                # CenterSpatialCropd(["image","mask"],roi_size=384),
                Resized(["image","mask"],spatial_size=self.output_size,mode=['bicubic','nearest']),
                NormalizeIntensityd(["image"],channel_wise=True),
                ToTensord(["image","mask"]),
            ])
    def __call__(self,  sample):
        sample = self.transform(sample)

        image = sample["image"]
        label = sample["mask"]
        if image.shape[0] == 1:
            image = image.repeat(3,1,1)
        if label.shape[0] == 3:
            label = label[0].unsqueeze(0)
        
        label = torch.where(label > 0, torch.tensor(1), torch.tensor(0))
        label = label.to(torch.long)
        sample.update({"image":image,"mask":label})
        return sample


class ShuffleOrgansd(MapTransform):
    def __init__(self,keys):
        self.keys = keys
    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            d[key] = self.shuffle_organs(d[key])
        return d
    
    def shuffle_organs(self,text: str) -> str:
        pattern = r'((?:(?:upper|middle|lower|all|left|right)\s+)+lung)'

        matches = [(m.start(), m.end(), m.group()) for m in re.finditer(pattern, text)]
        if len(matches) <= 1:
            return text
        
        parts = [m[2] for m in matches]
        shuffled = parts[:]
        random.shuffle(shuffled)
        
        new_text = text
        for (start, end, _), new in zip(reversed(matches), reversed(shuffled)):
            new_text = new_text[:start] + new + new_text[end:]
        
        return new_text
        
class RemoveTextd(MapTransform,RandomizableTransform):
    def __init__(self,keys,prob=0.1,default_text = "pulmonary infection."):
        MapTransform.__init__(self,keys)
        RandomizableTransform.__init__(self,prob)
        self.default_text = default_text
    def __call__(self, data):
        d = dict(data)
        self.randomize(d)
        if not self._do_transform:
            return d

        for key in self.key_iterator(d):
            d[key] = self.default_text
        return d
 