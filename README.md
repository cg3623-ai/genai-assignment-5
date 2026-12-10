# sps_genai

This is my FastAPI project. It started as the Module 3 class activity (a simple
bigram text generator), and I kept adding to it for each assignment: a spaCy
embedding endpoint for Assignment 1, a CNN image classifier for Assignment 2,
and a GAN digit generator for Assignment 3. For Assignment 5 I added the GPT-2
question-answering model from the Module 9 activity, plus a second copy of it
that I post-trained with reinforcement learning so its answers follow a fixed
format.

## Setup

```bash
uv sync
uv run python -m spacy download en_core_web_md
```

Make sure you get `en_core_web_md` (or `lg`), not `en_core_web_sm` — the `sm`
one doesn't come with word vectors, so the embed endpoint won't work with it.

## How to run it

```bash
uv run fastapi dev app/main.py
```

Then go to http://127.0.0.1:8000/docs — you can try all the endpoints from
that page.

## Endpoints

- `GET /` — just a health check, returns hello world
- `POST /generate` — bigram text generation, body: `{"start_word": "the", "length": 20}`
- `POST /embed` — gives you the spaCy embedding of a word, body: `{"word": "king"}`
- `POST /classify` — upload an image and the CIFAR10 CNN tells you which of the
  10 classes it is, e.g. `{"predicted_class": 3, "class_name": "cat", "confidence": 0.87}`.
  The model weights are in `app/cifar10_cnn.pt` (train it yourself with
  `uv run python train_cifar10.py` if the file is missing).
- `POST /generate-image` — the GAN generates a handwritten digit (MNIST).
  Body: `{"seed": 42}` — the seed is optional, use it if you want the same
  digit again. You get back a base64-encoded 28x28 PNG, like
  `{"image_base64": "...", "seed": 42, "format": "png", "size": "28x28"}`.
  Weights are in `app/mnist_gan.pt` (train with `uv run python train_gan.py`,
  takes a while on CPU).
- `POST /generate_with_llm` — the Module 9 model: GPT-2 fine-tuned on the
  Nectar question-answering dataset. Body: `{"question": "What is the capital
  of France?", "max_length": 60}` (`max_length` is optional). You get back the
  question and the generated answer. The fine-tuned weights live in
  `app/gpt2_qa/` — that folder is too big for GitHub, so it is not in the repo.
  Run `uv run python train_gpt2_qa.py` to create it.
- `POST /generate_with_rl` — same request body, but this uses the
  RL post-trained version of the model in `app/gpt2_rl/` (also not in the
  repo, run `uv run python train_rl.py` after the fine-tuning script). Its
  answers are trained to always start with "That is a great question." and end
  with "let me know if you have any other questions."

## How the RL post-training works

`train_rl.py` runs in two stages. The reason for the first stage: when I
tried running REINFORCE straight from the fine-tuned model, it learned
nothing — the two format sentences almost never appear in its sampled
answers, so the reward signal has nothing to push on. Strict format
compliance (the answer starts with the opening sentence and ends with the
closing sentence, measured on 8 held-out questions, 4 samples each) was
0.000 before RL and stayed 0.000 after 60 epochs of RL.

So stage 1 is a short supervised warm-up: I take 80 question-answer pairs
from Nectar, keep only a short first sentence of each answer, wrap it in the
format ("That is a great question. <sentence> let me know if you have any
other questions."), and fine-tune for 10 epochs at a small learning rate.
After the warm-up alone, compliance was 0.688.

Stage 2 is the actual RL post-training, using the REINFORCE policy gradient
algorithm from the Module 11 code (the OpenAI Spinning Up version), starting
from the warmed-up model. One episode is one sampled answer to a question.
The reward is based on the format: partial credit for matching the start of
the opening phrase and for getting the closing phrase at the end, a big
bonus when the answer satisfies both, a penalty when it matches neither, and
a small penalty for very long answers. Each epoch samples a batch of
answers, gives every token of an episode the episode's full return as its
weight, and takes one Adam step on the loss `-(logp * return).mean()`. I ran
30 epochs at learning rate 1e-5 (a higher rate made the format collapse
after a while). After the RL stage, compliance was 0.719 on the same
held-out questions. The script prints the compliance before the warm-up,
after the warm-up, and after RL, so you can see the effect of each stage.

## Docker (if you want to run it that way)

```bash
docker build -t sps-genai .
docker run -p 8000:80 sps-genai
```
