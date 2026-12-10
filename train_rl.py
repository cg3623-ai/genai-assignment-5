import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

START_DIR = Path(__file__).parent / 'app' / 'gpt2_qa'
WARMUP_DIR = Path(__file__).parent / 'app' / 'gpt2_warmup'
OUT_DIR = Path(__file__).parent / 'app' / 'gpt2_rl'

OPENING = 'That is a great question.'
CLOSING = 'let me know if you have any other questions.'

PROMPTS = [
    'What is the capital of France?',
    'How do plants make food?',
    'Why is the sky blue?',
    'What is a black hole?',
    'How does a bicycle work?',
    'What causes the seasons?',
    'Why do we sleep?',
    'What is gravity?',
    'How do airplanes fly?',
    'What is the largest ocean on Earth?',
    'Why does the Moon change shape?',
    'What is photosynthesis?',
    'How do computers store information?',
    'What is the tallest mountain in the world?',
    'Why is the sea salty?',
    'How do bees make honey?',
    'What is an atom?',
    'Why do leaves change color in autumn?',
    'How does a rainbow form?',
    'What is the speed of light?',
]

EVAL_PROMPTS = [
    'What is the capital of Japan?',
    'How do magnets work?',
    'Why do stars shine?',
    'What is the deepest part of the ocean?',
    'How does the human heart work?',
    'What causes thunder?',
    'Why is fire hot?',
    'How do birds fly?',
]

WARMUP_EXAMPLES = 80
WARMUP_EPOCHS = 10
WARMUP_BATCH_SIZE = 4
WARMUP_LR = 5e-5
MAX_LEN = 128

EPOCHS = 30
PROMPTS_PER_EPOCH = 8
EPISODES_PER_PROMPT = 6
MAX_NEW_TOKENS = 28
LR = 1e-5
TEMPERATURE = 1.1


def first_answer(answers):
    if not answers:
        return None
    first = answers[0]
    if isinstance(first, dict):
        return first.get('answer') or first.get('text')
    return first


def load_warmup_examples(tokenizer):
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
        sentence = re.split(r'(?<=[.!?])\s+', answer)[0].strip()
        if not sentence.endswith('.'):
            continue
        if len(sentence) < 20 or len(sentence) > 45:
            continue
        if any(mark in sentence for mark in ('http', '*', '#', ':', ';')):
            continue
        wrapped = f'{OPENING} {sentence} {CLOSING}'
        prompt = f'Question: {question}\nAnswer:'
        prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
        answer_ids = tokenizer(' ' + wrapped, add_special_tokens=False)['input_ids']
        answer_ids = answer_ids + [tokenizer.eos_token_id]
        ids = prompt_ids + answer_ids
        if len(ids) > MAX_LEN:
            continue
        labels = [-100] * len(prompt_ids) + answer_ids
        examples.append((ids, labels))
        if len(examples) >= WARMUP_EXAMPLES:
            break
    return examples


class WarmupDataset(Dataset):
    def __init__(self, examples, pad_id):
        self.examples = examples
        self.pad_id = pad_id

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

    def collate(self, batch):
        max_len = max(len(ids) for ids, _ in batch)
        input_ids = []
        labels = []
        attention = []
        for ids, lab in batch:
            pad = max_len - len(ids)
            input_ids.append(ids + [self.pad_id] * pad)
            labels.append(lab + [-100] * pad)
            attention.append([1] * len(ids) + [0] * pad)
        return {
            'input_ids': torch.tensor(input_ids),
            'labels': torch.tensor(labels),
            'attention_mask': torch.tensor(attention),
        }


def warmup(model, tokenizer):
    examples = load_warmup_examples(tokenizer)
    print(f'Loaded {len(examples)} warm-up examples', flush=True)
    dataset = WarmupDataset(examples, tokenizer.pad_token_id)
    loader = DataLoader(dataset, batch_size=WARMUP_BATCH_SIZE, shuffle=True,
                        collate_fn=dataset.collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=WARMUP_LR)
    model.train()
    for epoch in range(WARMUP_EPOCHS):
        total_loss = 0.0
        for batch in loader:
            out = model(**batch)
            out.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += out.loss.item()
        print(f'warm-up epoch {epoch} loss {total_loss / len(loader):.4f}',
              flush=True)
    WARMUP_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(WARMUP_DIR)
    tokenizer.save_pretrained(WARMUP_DIR)
    print(f'Saved warm-up model to {WARMUP_DIR}', flush=True)


def prefix_fraction(text, phrase):
    matched = 0
    for a, b in zip(text, phrase):
        if a != b:
            break
        matched += 1
    return matched / len(phrase)


def closing_fraction(text):
    if text.endswith(CLOSING):
        return 1.0
    if CLOSING in text:
        return 0.5
    best = 0
    for k in range(1, len(CLOSING)):
        if text.endswith(CLOSING[:k]):
            best = k
    return best / len(CLOSING)


def shaped_reward(answer, n_tokens):
    if n_tokens == 0 or not answer.strip():
        return -5.0
    text = answer.strip()
    opening_credit = 10.0 * prefix_fraction(text, OPENING)
    closing_credit = 10.0 * closing_fraction(text)
    if closing_credit == 0.0:
        if 'let me know' in text:
            closing_credit += 3.0
        if 'other questions' in text:
            closing_credit += 3.0
    reward = opening_credit + closing_credit
    reward -= 0.1 * max(0, n_tokens - 22)
    if opening_credit >= 10.0 and closing_credit >= 10.0:
        reward += 50.0
    elif opening_credit == 0.0 and closing_credit == 0.0:
        reward -= 1.0
    return reward


def is_compliant(answer):
    text = answer.strip()
    return text.startswith(OPENING) and text.endswith(CLOSING)


def sample_episodes(model, tokenizer, prompt_ids, count):
    with torch.no_grad():
        output = model.generate(
            input_ids=prompt_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            num_return_sequences=count,
            pad_token_id=tokenizer.eos_token_id,
        )
    episodes = []
    for row in output:
        generated = row[prompt_ids.shape[1]:].tolist()
        if tokenizer.eos_token_id in generated:
            generated = generated[:generated.index(tokenizer.eos_token_id)]
        episodes.append(generated)
    return episodes


def batch_logp(model, prompt_ids_list, episodes):
    max_len = max(p.shape[1] + len(ep) for p, ep in zip(prompt_ids_list, episodes))
    pad_id = model.config.eos_token_id
    input_ids = torch.full((len(episodes), max_len), pad_id)
    for i, (p, ep) in enumerate(zip(prompt_ids_list, episodes)):
        seq = torch.cat([p[0], torch.tensor(ep)])
        input_ids[i, :seq.shape[0]] = seq
    out = model(input_ids=input_ids)
    logp = F.log_softmax(out.logits, dim=-1)
    token_logp = []
    for i, (p, ep) in enumerate(zip(prompt_ids_list, episodes)):
        start = p.shape[1] - 1
        rows = logp[i, start:start + len(ep)]
        token_logp.append(rows.gather(1, torch.tensor(ep).view(-1, 1)).squeeze(1))
    return torch.cat(token_logp)


def evaluate(model, tokenizer, samples_per_prompt=4):
    model.eval()
    total = 0
    good = 0
    for question in EVAL_PROMPTS:
        prompt = f'Question: {question}\nAnswer:'
        prompt_ids = tokenizer(prompt, return_tensors='pt')['input_ids']
        for episode in sample_episodes(model, tokenizer, prompt_ids,
                                       samples_per_prompt):
            answer = tokenizer.decode(episode, skip_special_tokens=True)
            total += 1
            if is_compliant(answer):
                good += 1
    model.train()
    return good / total


def main():
    random.seed(42)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(START_DIR)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(START_DIR)

    before = evaluate(model, tokenizer)
    print(f'Format compliance before warm-up: {before:.3f}', flush=True)

    warmup(model, tokenizer)

    after_warmup = evaluate(model, tokenizer)
    print(f'Format compliance after warm-up: {after_warmup:.3f}', flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    prompt_ids = {}
    for question in PROMPTS + EVAL_PROMPTS:
        prompt = f'Question: {question}\nAnswer:'
        prompt_ids[question] = tokenizer(prompt, return_tensors='pt')['input_ids']

    model.train()
    for epoch in range(EPOCHS):
        episodes = []
        episode_prompts = []
        ep_returns = []
        compliant = 0
        for question in random.sample(PROMPTS, PROMPTS_PER_EPOCH):
            sampled = sample_episodes(model, tokenizer, prompt_ids[question],
                                      EPISODES_PER_PROMPT)
            for episode in sampled:
                answer = tokenizer.decode(episode, skip_special_tokens=True)
                ret = shaped_reward(answer, len(episode))
                episodes.append(episode)
                episode_prompts.append(prompt_ids[question])
                ep_returns.append(ret)
                if is_compliant(answer):
                    compliant += 1
        total_tokens = sum(len(ep) for ep in episodes)
        optimizer.zero_grad()
        total_loss = 0.0
        for start in range(0, len(episodes), 8):
            chunk_eps = episodes[start:start + 8]
            chunk_prompts = episode_prompts[start:start + 8]
            chunk_weights = []
            for ep, ret in zip(chunk_eps, ep_returns[start:start + 8]):
                chunk_weights += [ret] * len(ep)
            logp = batch_logp(model, chunk_prompts, chunk_eps)
            weights = torch.tensor(chunk_weights, dtype=torch.float32)
            loss = -(logp * weights).sum() / total_tokens
            loss.backward()
            total_loss += loss.item()
        optimizer.step()
        mean_return = sum(ep_returns) / len(ep_returns)
        n_episodes = PROMPTS_PER_EPOCH * EPISODES_PER_PROMPT
        print(f'epoch {epoch} loss {total_loss:.4f} '
              f'mean return {mean_return:.3f} '
              f'compliance {compliant / n_episodes:.3f}', flush=True)
        if (epoch + 1) % 10 == 0:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(OUT_DIR)
            tokenizer.save_pretrained(OUT_DIR)

    after = evaluate(model, tokenizer)
    print(f'Format compliance after RL: {after:.3f}', flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print(f'Saved RL post-trained model to {OUT_DIR}')


if __name__ == '__main__':
    main()
