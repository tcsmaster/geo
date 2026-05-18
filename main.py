import torch.utils.data as data_utils
from datasets import Dataset
from torch import manual_seed
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from transformers import (
    AutoTokenizer,
    BERTModelforCausalLM,
    DataCollatorWithPadding,
    Trainer,
    TrainingArgs,
)

# make deterministic
manual_seed(0)

def main():
    tokenizer = AutoTokenizer.from_pretrained("SZTAKI-HLT/hubert-base-cc")
    tokenizer.pad_token_id = tokenizer.eos_token_id

    dataset = Dataset.from_list(data)
    dataset = dataset.map(lambda x: tokenizer(x["text"]), remove_columns=["text"])
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    dataloader = data_utils.DataLoader(
        dataset, batch_size=100, collate_fn=DataCollatorWithPadding(tokenizer)
    )
    model = BERTModelforCausalLM.from_pretrained('SZTAKI-HLT/hubert-base-cc')
    loss = CrossEntropyLoss()
    optimizer = Adam(lr = 0.01)
    args = TrainingArgs(model=model,data_collator=dataloader, compute_loss_func=loss, optimizers = optimizer,)
    trainer = Trainer(args=args, model=model,)
    trainer.train()
if __name__ == "__main__":
    main()
