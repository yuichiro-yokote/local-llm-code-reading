# CEVAL_SOURCE_BEGIN:case06/metrics.py
def accuracy(labels, predictions):
    """The contract requires nonempty sequences of equal length."""
    if len(labels) == 0 or len(labels) != len(predictions):
        raise ValueError("nonempty equal-length inputs required")
    correct = sum(label == pred for label, pred in zip(labels, predictions))
    return correct / len(labels)
# CEVAL_SOURCE_END:case06/metrics.py
