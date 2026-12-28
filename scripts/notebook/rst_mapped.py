"""Memory-map IsaNLP RST 3.2.2's CPU checkpoint, without a second state dict."""
from unittest.mock import patch


def load_parser():
    import torch
    from transformers import PreTrainedModel
    from deslopper.artifacts.plugins.discourse_models import RSTArtifact
    from isanlp_rst.dmrst_parser import predictor

    class ShapeOnly:
        # Construct the graph without materialising the initial random weights.
        def device(self, *args, **kwargs):
            return torch.device("meta")

        def load(self, path, **kwargs):
            if not kwargs["weights_only"]:
                raise ValueError("Expected a tensor-only checkpoint")
            return torch.load(path, weights_only=True, map_location="cpu", mmap=True)

        def __getattr__(self, name):
            return getattr(torch, name)

    original_load = torch.nn.Module.load_state_dict
    original_resize = PreTrainedModel.resize_token_embeddings

    def assign(module, state, **kwargs):
        if module is not None and isinstance(module, predictor.ParsingNet):
            assert all(p.is_meta for p in module.parameters())
            return original_load(module, state, strict=True, assign=True)
        return original_load(module, state, **kwargs)

    def resize(module, size):
        return original_resize(module, size, mean_resizing=False)

    with patch.object(predictor, "torch", ShapeOnly()), \
         patch.object(torch.nn.Module, "load_state_dict", assign), \
         patch.object(PreTrainedModel, "resize_token_embeddings", resize), torch.device("meta"):
        parser = RSTArtifact()._parser()
    net = parser.predictor.model
    cpu = torch.device("cpu")
    for obj in [parser.predictor, *net.modules()]:
        if hasattr(obj, "_cuda_device"):
            obj._cuda_device = cpu
    # HF non-persistent buffers are absent from the checkpoint.
    embeddings = net.encoder.transformer.embeddings
    n = embeddings.position_embeddings.num_embeddings
    embeddings.position_ids = torch.arange(n).expand((1, -1))
    embeddings.token_type_ids = torch.zeros((1, n), dtype=torch.long)
    if any(t.device.type != "cpu" for t in [*net.parameters(), *net.buffers()]):
        raise RuntimeError("Uninitialised tensor after loading the RST checkpoint")
    net.eval()
    return parser
