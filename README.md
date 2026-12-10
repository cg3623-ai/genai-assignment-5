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

`train_rl.py` uses the REINFORCE policy gradient algorithm from the Module 11
code (the OpenAI Spinning Up version). One episode is one sampled answer to a
question. The reward is based on the format: partial credit for matching the
start of the opening phrase and for getting the closing phrase at the end, a
big bonus when the answer satisfies both, a penalty when it matches neither,
and a small penalty for very long answers. Each epoch samples a batch of
answers, gives every token of an episode the episode's full return as its
weight, and takes one Adam step on the loss `-(logp * return).mean()`. The
script prints the share of sampled answers that follow the format before and
after training, so you can see the effect of the RL step.

## Docker (if you want to run it that way)

```bash
docker build -t sps-genai .
docker run -p 8000:80 sps-genai
```
