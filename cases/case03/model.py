# CEVAL_SOURCE_BEGIN:case03/model.py
def predict(features):
    return [int(value >= 0.6) for value in features]
# CEVAL_SOURCE_END:case03/model.py
