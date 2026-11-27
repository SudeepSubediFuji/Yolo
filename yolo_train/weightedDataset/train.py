import gc
import os

from FullTensorboardLogger import attach_tb_logger
import torch
from ultralytics import YOLO
from weighted_dataset import disable_weighted_sampling, enable_weighted_sampling


def DoubleFineTuning():
  # =========================================================
  # STAGE 1: Balanced Oversampling (YOLOWeightedDataset)
  # =========================================================
  print(
      "** Stage 1: Backbone freezing (freeze=6) + Class-Weighted Dataset **"
  )
  enable_weighted_sampling()

  try:
    model_s1 = YOLO("yolo26n.pt")
    attach_tb_logger(model_s1)

    model_s1.train(
        data="training_data.yaml",
        epochs=30,
        batch=36,
        imgsz=640,
        freeze=6,
        patience=7,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        project="./DoubleFineTuning1",
        name="run_stage1",
        device=0,
        verbose=True,
        hsv_v=0.4,
        hsv_s=0.7,
        degrees=15,
        scale=0.5,
        erasing=0.2,
        fliplr=0.5,
        perspective=0.0005,
        cls=1.0,
    )
    stage1_best_model = str(model_s1.trainer.best)
  finally:
    # Always restore default YOLODataset before Stage 2
    disable_weighted_sampling()

  if not os.path.exists(stage1_best_model):
    raise FileNotFoundError(
        f"Stage 1 checkpoint not found at {stage1_best_model}"
    )

  del model_s1
  gc.collect()
  torch.cuda.empty_cache()

  # =========================================================
  # STAGE 2: Default YOLODataset Calibration (freeze=0)
  # =========================================================
  print("** Stage 2: Unfrozen Calibration (freeze=0) + Default Dataset **")
  model_s2 = YOLO(stage1_best_model)
  attach_tb_logger(model_s2)

  model_s2.train(
      data="training_data.yaml",
      epochs=20,
      batch=36,
      imgsz=640,
      freeze=0,
      patience=5,
      optimizer="AdamW",
      lr0=0.0001,
      lrf=0.01,
      device=0,
      verbose=True,
      project="./DoubleFineTuning1",
      name="run_stage2",
      warmup_epochs=1.0,
      hsv_v=0.15,
      hsv_s=0.2,
      degrees=5.0,
      scale=0.3,
      erasing=0.0,
      cls=0.5,
      perspective=0.00,
      mosaic=0.0,
  )

  print(
      "Stage 2 completed. Checkpoint stored at:"
      f" {model_s2.trainer.best!s}"
  )

if __name__ == "__main__":
    # HardNegativeMining()
    DoubleFineTuning()
    # ./runs/detect/DoubleFineTuning2/run_stage2/weights/best.pt -> check required