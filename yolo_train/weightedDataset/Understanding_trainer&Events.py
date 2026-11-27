import cv2
from torch.utils.tensorboard import SummaryWriter
from ultralytics import YOLO
from ultralytics.utils.callbacks import get_default_callbacks

model = YOLO("yolo26n.pt")
writer = None 

train_batch_img = ["train_batch*.jpg"] ## on_train_epoch_end
val_batch_img = ["val_batch*.jpg"] ## on_val_end
box_batch_img = ["Box*.png"] ## on_fit_epoch_end
confusion_matrix_img = ["confusion_matrix*.png"] ## on_export_end
labels_and_result_img=["results.png","labels.jpg"] ## on_export_end


## operation mode exporter
# model.export(model,"engine")
## trainer -> self.save_dir = get_save_dir(self.args),self.epochs = self.args.epochs

def on_fit_epoch_end(trainer):
    print(f"trainer data:{trainer}")
    # Training arguments; the `data` key holds the list/tuple of datasets to fine-tune on.
    print(f"trainer items:{vars(trainer).keys()}")
    ## trainer items:dict_keys(['args', 'resume', 'device', 'accelerator', 'validator', 'metrics', 'plots', 'save_dir', 
    # 'wdir', 'last', 'best', 'save_period', 'batch_size', 'epochs', 'start_epoch', 'callbacks', 'ddp', 'world_size', 'model', 
    # 'data', 'ema', 'lf', 'optimizer', 'scheduler', 'best_fitness', 'fitness', 'loss', 'tloss', 'loss_names', 'csv', 'plot_idx', 
    # 'nan_recovery_attempts', 'stride', 'freeze_layer_names', 'amp', 'scaler', 'train_loader', 'test_loader', 'accumulate', 'stopper', 
    # 'stop', 'epoch_time', 'epoch_time_start', 'train_time_start', '_oom_retries', 'epoch', 'loss_items', 'lr'])
    print(f"trainer metrics:{trainer.metrics}")
    print(f"total epoch:{trainer.epochs}")
    print(f"Optimizer name:{trainer.optimizer}")
    # print(f"Save at {trainer.save_period}")
    # print(f"Accelerators:{trainer.accelerator}")
    # print(f"total batch:{trainer.cfg}")
    # print(f"last_epoch{trainer.last_epoch}")
    # print(f"first_epoch{trainer.first_epoch}")
    # for metrics in enumerate(trainer.metrics):
    #     # trainer metrics:{'metrics/precision(B)': 0.7880980562807245, 'metrics/recall(B)': 0.5606936416184971, 'metrics/mAP50(B)': 0.6450881726333475, 'metrics/mAP50-95(B)': 0.34608625790928194}
    #     print(f"metrics data: {metrics.keys()}")
    #     print(f"metrics value: {metrics.values()}")
    # print(f"Plots data check:{trainer.plots}")

## {
# PosixPath('/home/user/yolo_train/tensorboard_operation/runs/detect/train-3/labels.jpg'): {'data': None, 'timestamp': 1795659029.493146}, 
# PosixPath('/home/user/yolo_train/tensorboard_operation/runs/detect/train-3/train_batch0.jpg'): {'data': None, 'timestamp': 1795659035.438098}, 
# PosixPath('/home/user/yolo_train/tensorboard_operation/runs/detect/train-3/train_batch1.jpg'): {'data': None, 'timestamp': 1795659035.5393085}, 
# PosixPath('/home/user/yolo_train/tensorboard_operation/runs/detect/train-3/train_batch2.jpg'): {'data': None, 'timestamp': 1795659035.6426828}
# }


#     for i,plot in enumerate(trainer.plots.items()):
#         print(f"{i}. plots key{plot.keys()}")
#         print(f"plots value {plot.values()}")

# def plot_function(x,y):
#     print(x)
#     print(y)

# plot_function(**)

model.add_callback("on_fit_epoch_end",on_fit_epoch_end)
model.train(data="training_data.yaml",epochs=1,batch=8,verbose=False,device=0)

# def on_predict_batch_end():







# model.add_callback("on_predict_batch_end",on_predict_batch_end)

# def log_plot(trainer):
## add_callback -> is a disctioner of callback function and event to either invoke or create a new callback function with ultralytics recognised events 
# model.add_callback()




## event list
##     "on_train_end": on_train_end,
#     "on_val_start": on_val_start,
#     "on_predict_end": on_predict_end,
#     "on_export_start": on_export_start,
# }

## operational modes
        # (model, trainer, validator, predictor)

## to print default callbacks
# print(*get_default_callbacks().keys(),sep="\n")

## default callbacks location : ultralytics/utils/callable/base.py
## 
# default_callbacks = {
#     # Run in trainer
#     "on_pretrain_routine_start": [on_pretrain_routine_start],
#     "on_pretrain_routine_end": [on_pretrain_routine_end],
#     "on_train_start": [on_train_start],
#     "on_train_epoch_start": [on_train_epoch_start],
#     "on_train_batch_start": [on_train_batch_start],
#     "optimizer_step": [optimizer_step],
#     "on_before_zero_grad": [on_before_zero_grad],
#     "on_train_batch_end": [on_train_batch_end],
#     "on_train_epoch_end": [on_train_epoch_end],
#     "on_fit_epoch_end": [on_fit_epoch_end],  # fit = train + val
#     "on_model_save": [on_model_save],
#     "on_train_end": [on_train_end],
#     "on_params_update": [on_params_update],
#     "teardown": [teardown],
#     # Run in validator
#     "on_val_start": [on_val_start],
#     "on_val_batch_start": [on_val_batch_start],
#     "on_val_batch_end": [on_val_batch_end],
#     "on_val_end": [on_val_end],
#     # Run in predictor
#     "on_predict_start": [on_predict_start],
#     "on_predict_batch_start": [on_predict_batch_start],
#     "on_predict_postprocess_end": [on_predict_postprocess_end],
#     "on_predict_batch_end": [on_predict_batch_end],
#     "on_predict_end": [on_predict_end],
#     # Run in exporter
#     "on_export_start": [on_export_start],
#     "on_export_end": [on_export_end],
# }


# Trainer callbacks ----------------------------------------------------------------------------------------------------


# def on_pretrain_routine_start(trainer):
#     """Called at the beginning of the pre-training routine, before data loading and model setup."""


# def on_pretrain_routine_end(trainer):
#     """Called at the end of the pre-training routine, after data loading and model setup are complete."""


# def on_train_start(trainer):
#     """Called when the training starts, before the first epoch begins."""


# def on_train_epoch_start(trainer):
#     """Called at the start of each training epoch, before batch iteration begins."""


# def on_train_batch_start(trainer):
#     """Called at the start of each training batch, before the forward pass."""


# def optimizer_step(trainer):
#     """Called during the optimizer step. Reserved for custom integrations; not called by default."""


# def on_before_zero_grad(trainer):
#     """Called before the gradients are set to zero. Reserved for custom integrations; not called by default."""


# def on_train_batch_end(trainer):
#     """Called at the end of each training batch, after the backward pass and any optimizer step.

#     The optimizer step may be deferred to a later batch by gradient accumulation.
#     """


# def on_train_epoch_end(trainer):
#     """Called at the end of each training epoch, after all batches but before validation."""


# def on_fit_epoch_end(trainer):
#     """Called at the end of each fit epoch (train + val), after validation and any checkpoint save.

#     Also called once more after training with the final evaluation metrics of the best model.
#     """


# def on_model_save(trainer):
#     """Called when the model checkpoint is saved, after validation."""


# def on_train_end(trainer):
#     """Called when the training ends, after final evaluation of the best model."""


# def on_params_update(trainer):
#     """Called when the model parameters are updated. Reserved for custom integrations; not called by default."""


# def teardown(trainer):
#     """Called during the teardown of the training process."""


# # Validator callbacks --------------------------------------------------------------------------------------------------


# def on_val_start(validator):
#     """Called when the validation starts."""


# def on_val_batch_start(validator):
#     """Called at the start of each validation batch."""


# def on_val_batch_end(validator):
#     """Called at the end of each validation batch."""


# def on_val_end(validator):
#     """Called when the validation ends."""


# # Predictor callbacks --------------------------------------------------------------------------------------------------


# def on_predict_start(predictor):
#     """Called when the prediction starts."""


# def on_predict_batch_start(predictor):
#     """Called at the start of each prediction batch."""


# def on_predict_batch_end(predictor):
#     """Called at the end of each prediction batch."""


# def on_predict_postprocess_end(predictor):
#     """Called after the post-processing of the prediction ends."""


# def on_predict_end(predictor):
#     """Called when the prediction ends."""


# # Exporter callbacks ---------------------------------------------------------------------------------------------------


# def on_export_start(exporter):
#     """Called when the model export starts."""


# def on_export_end(exporter):
#     """Called when the model export ends."""
