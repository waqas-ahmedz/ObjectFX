import os
import json
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from typing import List, Optional

from objectfx.pipelines.prepare_inputs import prepare_inputs


class ObjectFXDataset(Dataset):
    def __init__(self, manifest_path: str, size: int = 512,
                 dilation_px: int = 20, max_samples: Optional[int] = None):
        with open(manifest_path) as f:
            self.samples = json.load(f)
        if max_samples is not None:
            self.samples = self.samples[:max_samples]
        self.size        = size
        self.dilation_px = dilation_px

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        try:
            out = prepare_inputs(
                background  = s["background"],
                seg_object  = s.get("seg_object") or s.get("object_crop"),
                object_mask = s["object_mask"],
                bbox        = s["bbox"],
                bbox_ref    = s["bbox_ref"],
                composite   = s["composite"],
                effect_mask = s["effect_mask"],
                size        = self.size,
                dilation_px = self.dilation_px,
            )
        except Exception as e:
            if not hasattr(self, "_retry_count"):
                self._retry_count = 0
            self._retry_count += 1
            if self._retry_count > 10:
                self._retry_count = 0
                raise RuntimeError(f"Too many consecutive dataset errors. Last: {e}")
            result = self.__getitem__((idx + 1) % len(self))
            self._retry_count = 0
            return result

        return {
            "background":      out["background"],
            "composite":       out["composite"],
            "naive_composite": out["naive_composite"],
            "masked_scene":    out["masked_scene"],
            "scene_object":    out["scene_object"],
            "seg_object":      out["seg_object"],
            "object_mask":     out["object_mask"],
            "effect_mask":     out["effect_mask"],
            "edit_mask":       out["edit_mask"],
            "bbox_norm":       out["bbox_norm"],
            "name":            s["name"],
            "source":          s["source"],
        }


class ObjectFXDataModule:
    def __init__(self, manifest_paths: List[str], size: int = 512, batch_size: int = 1,
                 num_workers: int = 4, dilation_px: int = 20, max_samples: Optional[int] = None):
        self.batch_size  = batch_size
        self.num_workers = num_workers
        datasets = []
        for p in manifest_paths:
            if p and os.path.exists(p):
                ds = ObjectFXDataset(p, size, dilation_px, max_samples)
                name = os.path.basename(os.path.dirname(p))
                print(f"  {name:<20s}: {len(ds):>6d} samples")
                datasets.append(ds)
            else:
                print(f"  MISSING: {p}")
        assert datasets, "No valid manifest paths provided."
        self.dataset = ConcatDataset(datasets)
        print(f"  {'Total':<20s}: {len(self.dataset):>6d} samples")

    def get_dataloader(self) -> DataLoader:
        return DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True,
                          num_workers=self.num_workers, pin_memory=True, drop_last=True)
