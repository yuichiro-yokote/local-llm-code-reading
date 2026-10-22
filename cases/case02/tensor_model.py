# CEVAL_SOURCE_BEGIN:case02/tensor_model.py
import torch
from torch import nn

class SequenceClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(8, 3)

    def forward(self, x):
        # x: [batch, time, feature]
        features = x.transpose(1, 2)
        pooled = features.mean(dim=2)
        logits = self.classifier(pooled)
        predicted = logits.argmax(dim=1)
        return features, pooled, logits, predicted
# CEVAL_SOURCE_END:case02/tensor_model.py
