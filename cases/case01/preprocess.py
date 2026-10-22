# CEVAL_SOURCE_BEGIN:case01/preprocess.py
def preprocess(values, offset=1.0, scale=2.0):
    if scale == 0:
        raise ValueError("scale must not be zero")
    return [max(0.0, (value - offset) / scale) for value in values]
# CEVAL_SOURCE_END:case01/preprocess.py
