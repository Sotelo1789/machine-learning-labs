"""CPU training, validation-only checkpoint selection, and auditable state hashes."""
import copy
import hashlib
import time
import torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def state_hash(model):
    result = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        result.update(name.encode())
        result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    x, y = data
    logits = model(x)
    pred = logits.argmax(1)
    return {'loss': nn.functional.cross_entropy(logits, y).item(),
            'accuracy': accuracy_score(y, pred),
            'macro_f1': f1_score(y, pred, labels=list(range(10)), average='macro', zero_division=0),
            'confusion_matrix': confusion_matrix(y, pred, labels=list(range(10))).tolist(),
            'predictions': pred.tolist(), 'labels': y.tolist()}


def fit(model, train, validation, epochs, batch_size, lr, order_seed):
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=lr)
    generator = torch.Generator().manual_seed(order_seed)
    # Fixed budgets. No test-set access in this function.
    x, y = train
    history, best, selected_epoch = [], None, 0
    best_score = None
    batch_hash = hashlib.sha256()
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        batch_hash.update(order.numpy().tobytes())
        total_loss = 0.0
        for idx in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        metrics = evaluate(model, validation)
        # Higher accuracy, then lower loss; earlier epoch wins exact ties.
        score = (metrics['accuracy'], -metrics['loss'])
        if best_score is None or score > best_score:
            best_score, best, selected_epoch = score, copy.deepcopy(model.state_dict()), epoch
        history.append({'epoch': epoch, 'train_loss': total_loss / len(x),
                        'validation_loss': metrics['loss'], 'validation_accuracy': metrics['accuracy']})
    elapsed = time.perf_counter() - start
    model.load_state_dict(best)
    return {'history': history, 'seconds': elapsed, 'epochs_completed': epochs,
            'selected_epoch': selected_epoch, 'batch_order_sha256': batch_hash.hexdigest(),
            'validation': {k: v for k, v in evaluate(model, validation).items()
                           if k not in ('predictions', 'labels', 'confusion_matrix')}}
