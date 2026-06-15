import argparse
from dataclasses import dataclass


@dataclass
class Args:
    vision_type: str
    bert_type: str
    project_dim: int
    vis_adapter_layers : str
    text_adapter_layers : str
    
    lr: float
    epochs: int
    batch_size: int
    weight_decay: float
    amp: bool
    early_stopping_patience: int
    print_frequency: int
    save_frequency: int
    save_dir: str
    reseume: bool
    moniter: str
    
    n_gpu: int
    main_rank: int
    
    dataset_dir: str
    dataset_name: str
    image_size: int
    seed: int
    num_workers: int
    
    save_path: str


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    # Model-Related
    parser.add_argument("--vision_type",
                        default="facebook/convnextv2-tiny-22k-224",
                        help="The type of vision backbone.")
    parser.add_argument("--bert_type",
                        default="bert-base-uncased",
                        help="The type of bert backbone.")
    parser.add_argument(
        "--vis_adapter_layers",
        default="[7,8,9,10,11,12,13,14,15,16,17,18]",
        type=str,
        help=
        "Specifies the 1-based indices of the visual encoder layers where Adapters should be inserted."
    )
    parser.add_argument(
        "--text_adapter_layers",
        default="[1,2,3,4,5,6,7,8,9,10,11,12]",
        type=str,
        help=
        "Specifies the 1-based indices of the text encoder (BERT) layers where Adapters should be inserted."
    )
    # Training-related
    parser.add_argument("--lr",
                        default=2e-4,
                        type=float,
                        help="Learning rate.")
    parser.add_argument("--epochs", default=100, type=int, help="Num epoches.")
    parser.add_argument("--batch_size",
                        default=32,
                        type=int,
                        help="Batch size.")
    parser.add_argument("--weight_decay",
                        default=1e-2,
                        type=float,
                        help="Weight decay.")
    parser.add_argument("--amp", action="store_true", help="Whther use amp.")
    parser.add_argument("--early_stopping_patience",
                        default=30,
                        type=int,
                        help="Early stopping patience.")
    parser.add_argument("--print_frequency",
                        default=1,
                        type=int,
                        help="Log printing frequency.")
    parser.add_argument("--save_frequency",
                        default=5,
                        type=int,
                        help="Checkpoint saving frequency.")
    parser.add_argument("--save_dir",
                        default="/data/dsj/cdy/results/",
                        help="Model and log save path.")
    parser.add_argument("--reseume",
                        action="store_true",
                        help="Wherther resume training.")
    parser.add_argument("--moniter", default="Dice", help="Moniter metric.")
    # Distributed
    parser.add_argument("--n_gpu", default=2, type=int, help="N GPU to use.")
    parser.add_argument("--main_rank", default=0, type=int, help="Main rank.")

    # Dataset-related
    """
    Data sets dir should be:
    .../dataset_dir/
        |
        -/[dataset name]/
        -/[dataset name]/
                |
                -img/
                -mask/
                annotation.json
        -/[dataset name]/
        ...
    """
    parser.add_argument("--dataset_dir",
                        default="/home/cdy/",
                        help="Path to dataset dir.")
    parser.add_argument("--dataset_name",
                        default="QaTa-COV19",
                        help="Dataset name.")
    parser.add_argument("--image_size",
                        default=224,
                        type=int,
                        help="The size of image.")
    parser.add_argument("--seed", default=3407, type=int, help="Random seed.")
    parser.add_argument("--num_workers",
                        default=2,
                        type=int,
                        help="The number of process Dataloader used.")
    if args is not None:
        args = parser.parse_args(args)
    else:
        args = parser.parse_args()
    return args
