import numpy as np
from ultralytics.data import build
from ultralytics.data.dataset import YOLODataset

ORIGINAL_YOLO_DATASET = YOLODataset

class YOLOWeightedDataset(YOLODataset):

  def __init__(self, *args, mode="train", **kwargs):
    super().__init__(*args, **kwargs)
    self.train_mode = "train" in self.prefix

    if self.train_mode:
      self.count_instances()
      class_weights = np.sum(self.counts) / self.counts
      self.agg_func = np.mean
      self.class_weights = np.array(class_weights)
      self.weights = self.calculate_weights()
      self.probabilities = self.calculate_probabilities()

  def count_instances(self):
    self.counts = [0 for _ in range(len(self.data["names"]))]
    for label in self.labels:
      cls = label["cls"].reshape(-1).astype(int)
      for id in cls:
        self.counts[id] += 1
    self.counts = np.array(self.counts)
    self.counts = np.where(self.counts == 0, 1, self.counts)

  def calculate_weights(self):
    weights = []
    for label in self.labels:
      cls = label["cls"].reshape(-1).astype(int)
      if cls.size == 0:
        weights.append(1.0)
        continue
      weight = self.agg_func(self.class_weights[cls])
      weights.append(weight)
    return weights

  def calculate_probabilities(self):
    total_weight = sum(self.weights)
    return [w / total_weight for w in self.weights]

  def __getitem__(self, index):
    if not self.train_mode:
      return self.transforms(self.get_image_and_label(index))
    index = np.random.choice(len(self.labels), p=self.probabilities)
    return self.transforms(self.get_image_and_label(index))


def enable_weighted_sampling():
  build.YOLODataset = YOLOWeightedDataset


def disable_weighted_sampling():
  build.YOLODataset = ORIGINAL_YOLO_DATASET