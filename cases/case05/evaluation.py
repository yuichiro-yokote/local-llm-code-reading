# CEVAL_SOURCE_BEGIN:case05/evaluation.py
import torch

class Standardizer:
    def fit(self, x):
        self.mean = x.mean(dim=0)
        self.std = x.std(dim=0, unbiased=False).clamp_min(1e-6)
        return self

    def transform(self, x):
        return (x - self.mean) / self.std

def run_experiment(x_all, y_all, split_at, model, optimizer):
    # Rows before split_at are training rows; the rest are held-out validation rows.
    scaler = Standardizer().fit(x_all)
    x_train = scaler.transform(x_all[:split_at])
    x_valid = scaler.transform(x_all[split_at:])
    y_train, y_valid = y_all[:split_at], y_all[split_at:]
    model.train()
    optimizer.zero_grad()
    loss = torch.nn.functional.cross_entropy(model(x_train), y_train)
    loss.backward()
    optimizer.step()
    model.train()
    with torch.no_grad():
        predictions = model(x_valid).argmax(dim=1)
    return (predictions == y_valid).float().mean().item()

def make_model():
    return torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.ReLU(),
        torch.nn.Dropout(p=0.5), torch.nn.Linear(8, 2)
    )
# CEVAL_SOURCE_END:case05/evaluation.py
