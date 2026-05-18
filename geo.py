from collections.abc import MutableMapping

import torch
from torch.optim import Optimizer, required
from transformers import (
    BERTModelforCausalLM,
    PreTrainedTokenizer,
)


class MyBERT(Module):
    """Huggingface LLM wrapper.

    Args:
        tokenizer: The tokenizer used for preprocessing the text data. Needed
            since the model needs to know the padding token id.
    """

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        super().__init__()
        config = AutoConfig.from_pretrained("hubert")
        config.pad_token_id = tokenizer.pad_token_id
        self.hf_model = BERTModelforCausalLM.from_pretrained(
            "hubert", config=config
        )
    def forward(self, data: MutableMapping) -> Tensor:
        """Run the model forward pass and move inputs to the correct device.

        Args:
            data: A dict-like data structure with `input_ids` inside.
                This is the default data structure assumed by Huggingface
                dataloaders.

        Returns:
            logits: An `(batch_size, n_classes)`-sized tensor of logits.
        """
        device = next(self.parameters()).device
        input_ids = data["input_ids"].to(device)
        output_dict = self.hf_model(input_ids)
        return output_dict.logits


class GEO(Optimizer):
    def __init__(
        self, 
        params,
        learning_rate:float=required,
        sinkhorn_iterations:int = 20,
        ns_iterations:int = 5
    ) -> None:
        defaults = dict(learning_rate = learning_rate, sinkhorn_iterations=sinkhorn_iterations, ns_iterations=ns_iterations)
        super(GEO, self).__init__(params, defaults)
    def step(self):
        # TODO: kfac for activations, N-S for weignts
        for group in self.param_groups:
            pass

    def batch_size_fn(self,x: MutableMapping):
        """Return the batch size for a dict-like batch.

        Returns:
            Batch size for the input batch.
        """
        return x["input_ids"].shape[0]
    def NewtonSchulz(self,G:torch.Tensor, steps:int=5, eps:float=1e-7):
        assert G.ndim == 2
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G.bfloat16()
        X /= (X.norm() + eps)
        if G.size(0) > G.size(1):
            X = X.T
        for _ in range(steps):
            A = X @ X.T
            B = b * A + c * A @ A
            X = a * X + B @ X
        if G.size(0) > G.size(1):
            X = X.T
        return X
