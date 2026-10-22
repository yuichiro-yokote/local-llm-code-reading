# CEVAL_SOURCE_BEGIN:case03/main.py
from data import load_rows, prepare
from model import predict
from metrics import accuracy

def run():
    rows = load_rows()
    features, labels = prepare(rows)
    predictions = predict(features)
    return {"n": len(labels), "accuracy": accuracy(labels, predictions)}

if __name__ == "__main__":
    print(run())
# CEVAL_SOURCE_END:case03/main.py
