# CEVAL_SOURCE_BEGIN:case09/train.py
def experiment(loader, train_epoch, evaluate, model):
    for epoch in range(10):
        train_epoch(model, loader["train"])
    accuracy = evaluate(model, loader["test"])
    print({"final_test_accuracy": accuracy})
    return accuracy
# CEVAL_SOURCE_END:case09/train.py
