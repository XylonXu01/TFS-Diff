import json
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from data import util


def _partition_paths(dataset, dataroot, split):
    """Align all modalities by sample ID and honor an optional split manifest."""
    fields = [f"img{i}_sr_paths" for i in (1, 2, 3)] + ["hr_path"]
    if dataset.need_LR:
        fields.extend(f"img{i}_lr_paths" for i in (1, 2, 3))

    manifest = Path(dataroot) / "splits.json"
    if not manifest.is_file():
        return  # Existing datasets can use separate directories for each split.
    parts = json.loads(manifest.read_text(encoding="utf-8"))
    if set(parts) != {"train", "val", "test"} or split not in parts:
        raise ValueError("Expected train, val and test partitions")
    ids = set()
    for name, members in parts.items():
        if not isinstance(members, list) or not members or not all(
            isinstance(item, str) and item for item in members
        ):
            raise ValueError(f"Invalid sample list in {name}")
        if len(set(members)) != len(members) or ids.intersection(members):
            raise ValueError(f"Duplicate or overlapping sample IDs in {name}")
        ids.update(members)

    for field in fields:
        paths = getattr(dataset, field)
        index = {Path(path).stem: path for path in paths}
        if len(index) != len(paths) or index.keys() != ids:
            raise ValueError(f"Unpaired or unassigned files in {field}")
        setattr(dataset, field, [index[key] for key in parts[split]])


class FusionDataset(Dataset):
    """Aligned TFS-Diff inputs with the original public tensor keys."""

    def __getattr__(self, name):
        # Old dataset clients may access the per-modality path lists directly.
        for index, prefix in enumerate(("First", "Second", "Third"), start=1):
            for kind in ("lr", "sr"):
                if name == f"{prefix}_{kind}_path":
                    return object.__getattribute__(self, f"img{index}_{kind}_paths")
        raise AttributeError(name)

    def __init__(self, dataroot, datatype, l_resolution=16, r_resolution=128, split='train', data_len=-1, need_LR=False):
        self.datatype = datatype
        self.l_res = l_resolution
        self.r_res = r_resolution
        self.data_len = data_len
        self.need_LR = need_LR
        self.split = split

        if datatype == 'img':
            self.sr_path = util.get_paths_from_images(
                '{}/sr_{}_{}'.format(dataroot, l_resolution, r_resolution))
            self.hr_path = util.get_paths_from_images(
                '{}/hr_{}'.format(dataroot, r_resolution))
            if self.need_LR:
                self.lr_path = util.get_paths_from_images(
                    '{}/lr_{}'.format(dataroot, l_resolution))
            self.dataset_len = len(self.hr_path)
            if self.data_len <= 0:
                self.data_len = self.dataset_len
            else:
                self.data_len = min(self.data_len, self.dataset_len)
        
        elif datatype == 'Fusion':
            self.img1_sr_paths = util.get_paths_from_images(
                '{}/1_sr_{}_{}'.format(dataroot, l_resolution, r_resolution))
            
            self.img2_sr_paths = util.get_paths_from_images(
                '{}/2_sr_{}_{}'.format(dataroot, l_resolution, r_resolution))
            
            self.img3_sr_paths = util.get_paths_from_images(
                '{}/3_sr_{}_{}'.format(dataroot, l_resolution, r_resolution))

            self.hr_path = util.get_paths_from_images(
                '{}/hr_{}'.format(dataroot, r_resolution))
            
            if self.need_LR: # 训练时不需要低分辨率图像
                self.img1_lr_paths = util.get_paths_from_images(
                    '{}/1_lr_{}'.format(dataroot, l_resolution))
                self.img2_lr_paths = util.get_paths_from_images(
                    '{}/2_lr_{}'.format(dataroot, l_resolution))
                self.img3_lr_paths = util.get_paths_from_images(
                    '{}/3_lr_{}'.format(dataroot, l_resolution))
                
            _partition_paths(self, dataroot, split)
            self.dataset_len = len(self.hr_path)

            if self.data_len <= 0:
                self.data_len = self.dataset_len
            else:
                self.data_len = min(self.data_len, self.dataset_len)
            
        else:
            raise NotImplementedError(
                'data_type [{:s}] is not recognized.'.format(datatype))

    def __len__(self):
        return self.data_len

    def __getitem__(self, index):
        def read_rgb(path):
            with Image.open(path) as image:
                return image.convert("RGB")

        if self.datatype == "Fusion":
            modalities = (1, 2, 3)
            images = {}
            if self.need_LR:
                for modality in modalities:
                    paths = getattr(self, f"img{modality}_lr_paths")
                    images[f"{modality}_LR"] = read_rgb(paths[index])
            for modality in modalities:
                paths = getattr(self, f"img{modality}_sr_paths")
                images[f"{modality}_SR"] = read_rgb(paths[index])
        else:
            images = {"SR": read_rgb(self.sr_path[index])}
            if self.need_LR:
                images["LR"] = read_rgb(self.lr_path[index])
        images["HR"] = read_rgb(self.hr_path[index])
        tensors = util.transform_augment(
            list(images.values()), split=self.split, min_max=(-1, 1)
        )
        sample = dict(zip(images, tensors))
        sample["Index"] = index
        if self.datatype == "Fusion":
            img1, img2, img3 = sample["1_SR"], sample["2_SR"], sample["3_SR"]
            sample["1_2_3_SR"] = torch.cat((img1, img2, img3), dim=0)
            if self.need_LR:
                img1_lr, img2_lr, img3_lr = sample["1_LR"], sample["2_LR"], sample["3_LR"]
                sample["1_2_3_LR"] = torch.cat((img1_lr, img2_lr, img3_lr), dim=0)
        return sample


LRHRDataset = FusionDataset
