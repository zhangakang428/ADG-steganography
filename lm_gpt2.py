"""
GPT-2 language model backbone for generative linguistic steganography.
Uses Hugging Face GPT2LMHeadModel with incremental KV caching (DynamicCache)
so sender (embedding) and receiver (extraction) produce bit-identical distributions in O(T) time.
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, DynamicCache


class GPT2Backbone:
	def __init__(self, model_name="gpt2", device=None):
		self.model_name = model_name
		self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
		self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
		self.model = GPT2LMHeadModel.from_pretrained(model_name).to(self.device)
		self.model.eval()
		self.vocab_size = self.model.config.vocab_size
		self.bos_token_id = self.tokenizer.eos_token_id

		# Suppress EOS and newline/control tokens so each generated sentence stays on a single clean line
		blocked = {self.tokenizer.eos_token_id}
		for tid in range(self.vocab_size):
			decoded = self.tokenizer.decode([tid])
			if "\n" in decoded or "\r" in decoded or "\x00" in decoded:
				blocked.add(tid)
		self.blocked_ids = sorted(blocked)
		self._blocked_tensor = torch.tensor(self.blocked_ids, dtype=torch.long, device=self.device)

	def new_cache(self):
		return DynamicCache()

	@torch.no_grad()
	def next_probs(self, last_token_id, cache):
		"""Advance KV-cache by one token and return masked, normalized next-token probability tensor."""
		inp = torch.tensor([[int(last_token_id)]], dtype=torch.long, device=self.device)
		out = self.model(inp, cache=cache, use_cache=True)
		logits = out.logits[0, -1, :]
		probs = torch.softmax(logits, dim=-1)
		probs = probs.clone()
		probs[self._blocked_tensor] = 0.0
		probs = probs / probs.sum()
		return probs

	def sample_start_token(self):
		"""Sample the initial token w_1 from <|endoftext|> without embedding secret bits."""
		cache = self.new_cache()
		probs = self.next_probs(self.bos_token_id, cache)
		first_id = int(torch.multinomial(probs, 1).item())
		return first_id, cache

	def is_sentence_end(self, token_ids, min_len=8, max_len=40):
		if len(token_ids) >= max_len:
			return True
		if len(token_ids) >= min_len:
			last_piece = self.tokenizer.decode([token_ids[-1]]).rstrip()
			if last_piece.endswith((".", "!", "?")):
				return True
		return False

	def decode_clean_if_roundtrip_exact(self, token_ids):
		"""
		Return single-line text iff BPE re-encoding recovers the exact token_ids sequence.
		Guarantees 100% lossless secret extraction from raw plain-text .txt files without side-channel token IDs.
		"""
		text = self.tokenizer.decode(token_ids).strip()
		if not text or "\n" in text or "\r" in text:
			return None
		if self.tokenizer.encode(text) != list(token_ids):
			return None
		return text

	@torch.no_grad()
	def sentence_perplexity(self, token_ids):
		"""Compute base GPT-2 perplexity exp(-1/T * sum log p_LM(w_t | w_<t)) of a generated token sequence."""
		seq = [self.bos_token_id] + list(token_ids)
		inp = torch.tensor([seq], dtype=torch.long, device=self.device)
		out = self.model(inp, use_cache=False)
		log_probs = torch.log_softmax(out.logits[0, :-1, :], dim=-1)
		target = torch.tensor(token_ids, dtype=torch.long, device=self.device)
		nll = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1).mean().item()
		return float(torch.exp(torch.tensor(nll)).item())
