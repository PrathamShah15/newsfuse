"""Optional abstractive stage: a sequence-to-sequence model rephrases the chosen sentences.

Needs `pip install newsfuse[rewrite]` and downloads model weights on first use. The pipeline never trusts the output:
see `pipeline.summarize`.
"""

from __future__ import annotations


class Seq2SeqRewriter:
    def __init__(self, model: str = "facebook/bart-large-cnn", max_words: int = 110, beams: int = 4) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model).eval()
        self.max_tokens = int(max_words * 1.4)
        self.beams = beams

    def __call__(self, sentences: list[str]) -> str:
        batch = self.tokenizer(" ".join(sentences), return_tensors="pt", truncation=True, max_length=1024)
        batch.pop("token_type_ids", None)
        with self._torch.no_grad():
            out = self.model.generate(
                **batch, max_new_tokens=self.max_tokens, min_length=0, num_beams=self.beams, no_repeat_ngram_size=3
            )
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
