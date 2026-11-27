from pathlib import Path

import cv2
import torch
from torch.utils.tensorboard import SummaryWriter

TARGET_PREFIXES = ("model.0.","model.7.","model.8.","model.9.","model.10.","model.15.","model.22.","model.23.")

class FullTensorboardLogger:
   """Logs weight & gradient histograms, images, and hyperparameters to TensorBoard."""
   
   def __init__(self):
     self.writer = None
     self._last_grad_epoch = -1
 
   def on_train_start(self, trainer):
     self.writer = SummaryWriter(log_dir=str(trainer.save_dir))
     self._last_grad_epoch = -1
 
 ## here gradient display error
   def on_before_zero_grad(self, trainer):
     """Capture finite gradients right before optimizer.zero_grad() clears them."""
     if self.writer is None:
       return
     epoch = trainer.epoch
     is_log_epoch = (epoch % 5 == 0) or (epoch == trainer.epochs - 1)
 
     # Log once per selected epoch (avoids relying on non-existent trainer.batch_i)
     if is_log_epoch and self._last_grad_epoch != epoch:
       logged_any = False
       for name, param in trainer.model.named_parameters():
         if param.requires_grad and param.grad is not None:
           if name.startswith(TARGET_PREFIXES) and name.endswith("weight"):
             grad_cpu = param.grad.detach().float().cpu()
             # Skip step if AMP scaler hit Inf/NaN on the very first batch
             if torch.isfinite(grad_cpu).all():
               self.writer.add_histogram(f"gradients/{name}", grad_cpu, epoch)
               logged_any = True
 
       if logged_any:
         self._last_grad_epoch = epoch
         self.writer.flush()
 
   def on_fit_epoch_end(self, trainer):
     if self.writer is None:
       return
     epoch = trainer.epoch
     is_log_epoch = (epoch % 5 == 0) or (epoch == trainer.epochs - 1)
 
     if is_log_epoch:
       for name, param in trainer.model.named_parameters():
         if name.startswith(TARGET_PREFIXES) and name.endswith("weight"):
           self.writer.add_histogram(
               f"weights/{name}", param.data.detach().float().cpu(), epoch
           )
 
     save_dir = Path(trainer.save_dir)
     for extension in ["train_batch*.jpg", "val_batch*.jpg"]:
       for img_path in sorted(save_dir.glob(extension)):
         img_bgr = cv2.imread(str(img_path))
         if img_bgr is not None:
           img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
           self.writer.add_image(
               f"batches/{img_path.name}",
               img_tensor=img_rgb,
               global_step=epoch,
               dataformats="HWC",
           )
     self.writer.flush()
 
   def on_train_end(self, trainer):
     if self.writer is None:
       return
     save_dir = Path(trainer.save_dir)
     final_pattern = [
         "BoxF1_curve.png",
         "BoxP_curve.png",
         "BoxPR_curve.png",
         "BoxR_curve.png",
         "confusion_matrix*.png",
         "labels.jpg",
         "results.png",
     ]
     for pattern in final_pattern:
       for img_path in sorted(save_dir.glob(pattern)):
         img_bgr = cv2.imread(str(img_path))  # Wrapped in str()
         if img_bgr is not None:
           img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
           self.writer.add_image(
               f"results/{img_path.name}",
               img_rgb,
               trainer.epoch,
               dataformats="HWC",
           )
 
     hparams = {
         "lr0": float(trainer.args.lr0),
         "lrf": float(trainer.args.lrf),
         "cls": float(trainer.args.cls),
         "batch": int(trainer.args.batch),
         "freeze": int(trainer.args.freeze or 0),
     }
     metrics = {
         f"hparam/{k}": float(v)
         for k, v in trainer.metrics.items()
         if isinstance(v, (int, float))
     }
     self.writer.add_hparams(
         hparam_dict=hparams, metric_dict=metrics, global_step=trainer.epoch
     )
 
     self.writer.flush()
     self.writer.close()
     self.writer = None

def attach_tb_logger(yolo_model):
    tb_logger = FullTensorboardLogger()
    yolo_model.add_callback("on_train_start",tb_logger.on_train_start)
    yolo_model.add_callback("on_before_zero_grad",tb_logger.on_before_zero_grad)
    yolo_model.add_callback("on_fit_epoch_end",tb_logger.on_fit_epoch_end)
    yolo_model.add_callback("on_train_end",tb_logger.on_train_end)