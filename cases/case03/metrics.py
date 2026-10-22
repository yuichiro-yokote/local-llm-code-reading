# CEVAL_SOURCE_BEGIN:case03/metrics.py
def accuracy(labels, predictions):
    if not labels or len(labels) != len(predictions):
        raise ValueError("nonempty equal-length inputs required")
    return sum(y == p for y, p in zip(labels, predictions)) / len(labels)
# CEVAL_SOURCE_END:case03/metrics.py
