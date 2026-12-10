import random
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = 'openai-community/gpt2'
OUT_DIR = Path(__file__).parent / 'app' / 'gpt2_qa'
MAX_EXAMPLES = 400
MAX_LEN = 128
BATCH_SIZE = 4
EPOCHS = 1
LR = 5e-5


def first_answer(answers):
    if not answers:
        return None
    first = answers[0]
    if isinstance(first, dict):
        return first.get('answer') or first.get('text')
    return first


def load_examples(tokenizer):
    dataset = load_dataset(
        'parquet',
        data_files='hf://datasets/berkeley-nest/Nectar@main/data/rlaif.parquet',
        split='train',
        streaming=True,
    )
    examples = []
    for row in dataset:
        question = (row.get('question') or row.get('prompt') or '').strip()
        if 'Human:' in question:
            question = question.split('Human:', 1)[1]
            question = question.split('Assistant:', 1)[0].strip()
        answer = first_answer(row.get('answers'))
        if answer is None:
            continue
        answer = ' '.join(answer.split())
        if len(question) < 10 or len(question) > 200:
            continue
        if '\n' in question or 'http' in question:
            continue
        if len(answer) < 20 or len(answer) > 400:
            continue
        text = f'Question: {question}\nAnswer: {answer}'
        ids = tokenizer(text, add_special_tokens=False)['input_ids']
        ids = ids + [tokenizer.eos_token_id]
        if len(ids) > MAX_LEN:
            continue
        examples.append(ids)
        if len(examples) >= MAX_EXAMPLES:
            break
    return examples


class QADataset(Dataset):
    def __init__(self, examples, pad_id):
        self.examples = examples
        self.pad_id = pad_id

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

    def collate(self, batch):
        max_len = max(len(x) for x in batch)
        input_ids = []
        labels = []
        attention = []
        for ids in batch:
            pad = max_len - len(ids)
            input_ids.append(ids + [self.pad_id] * pad)
            labels.append(ids + [-100] * pad)
            attention.append([1] * len(ids) + [0] * pad)
        return {
            'input_ids': torch.tensor(input_ids),
            'labels': torch.tensor(labels),
            'attention_mask': torch.tensor(attention),
        }


def main():
    random.seed(42)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    examples = load_examples(tokenizer)
    print(f'Loaded {len(examples)} QA examples')
    dataset = QADataset(examples, tokenizer.pad_token_id)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        collate_fn=dataset.collate)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for step, batch in enumerate(loader):
            out = model(**batch)
            out.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += out.loss.item()
            if (step + 1) % 10 == 0:
                print(f'epoch {epoch} step {step + 1}/{len(loader)} '
                      f'loss {total_loss / (step + 1):.4f}', flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print(f'Saved fine-tuned model to {OUT_DIR}')


if __name__ == '__main__':
    main()
