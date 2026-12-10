from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LLMGenerator:
    def __init__(self, checkpoint=None):
        if checkpoint is None:
            checkpoint = Path(__file__).parent / 'gpt2_qa'
        self.checkpoint = Path(checkpoint)
        self.tokenizer = None
        self.model = None

    def load(self):
        if self.model is not None:
            return
        if not self.checkpoint.exists():
            raise FileNotFoundError(
                f'Checkpoint folder {self.checkpoint} is missing. '
                'Run train_gpt2_qa.py (and train_rl.py for the RL model) '
                'to create it.')
        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        self.model = AutoModelForCausalLM.from_pretrained(self.checkpoint)
        self.model.eval()

    def generate(self, question, max_length=60) -> dict:
        self.load()
        prompt = f'Question: {question}\nAnswer:'
        inputs = self.tokenizer(prompt, return_tensors='pt')
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs['input_ids'].shape[1]:]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return {'question': question, 'generated_text': answer.strip()}
