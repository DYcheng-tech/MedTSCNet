# -*- coding: utf-8 -*-
import numpy as np
import cv2
from torch.utils.data import Dataset
from typing import Callable
import os
import PIL.Image as Image
import json
import torch
from transformers import BertTokenizer
from typing import Literal, Optional
def correct_dims(*images):
    corr_images = []
    for img in images:
        if len(img.shape) == 2:
            corr_images.append(np.expand_dims(img, axis=2))
        else:
            corr_images.append(img)

    if len(corr_images) == 1:
        return corr_images[0]
    else:
        return corr_images



class CXRDataset(Dataset):
    def __init__(self, directory: str, split: Literal["train", "val", "test"] = "train", transform: Optional[Callable] = None,
                 image_size: int = 224, tokenizer: str = "bert-base-uncased",r=1) -> None:
        """
            /directory
                |
                /train
                    |
                    /img
                    /mask
                /val
                /test
                annotation.json
        """
        self.dataset_path = directory
        self.image_size = image_size
        self.image_path = os.path.join(self.dataset_path ,'img')
        self.mask_path = os.path.join(self.dataset_path ,'mask')
        annotation  = open(os.path.join(self.dataset_path,"annotation.json"),"r")
        annotation = json.load(annotation)
        self.samples = annotation[split]
        self.transform = transform
        self.tokenizer = BertTokenizer.from_pretrained(tokenizer,local_files_only=True)
        self.r = r

    def __len__(self):
        return len(self.samples)//self.r

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image_filename = sample["Image"]

        # read image
        image_name = os.path.join(self.image_path,image_filename)
        # read mask image
        mask_name = os.path.join(self.mask_path,image_filename)

        text = sample["Text"]
        sample = {"image": image_name, "mask": mask_name,"text": text}
        sample = self.transform(sample)
        image = sample["image"]
        mask = sample["mask"]
        text = sample["text"]
        return image, text, mask, image_filename



