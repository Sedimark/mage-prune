from modelpruner.interfaces import model_loader, model_inspector, unstructured_pruner
import torch


cfg = {
    "model": {
        "type": "torch",
        "path": "model.pth",
    },
    "output_path": "pruned_model.pth",
}

model = model_loader.load_model(cfg["model"])
model_inspector.get_model_info(model)

pruned_model = unstructured_pruner.apply_unstructured_pruning(model)
model_inspector.get_pruned_model_info(model, model, pruned_model)

torch.save(pruned_model, cfg["output_path"])
