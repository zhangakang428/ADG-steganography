"""
Unified generative linguistic steganography benchmark supporting:
- Backbones: GPT-2 (pretrained Hugging Face GPT-2) and LSTM (trained 2-layer LSTM)
- Algorithms: Bins (Fang et al. 2017), Huffman (Yang et al. 2018a),
  Patient-Huffman (Dai & Cai 2019), Arithmetic Coding (Ziegler et al. 2019), and ADG (Zhang et al. 2021)
- End-to-end pipeline: stegotext generation -> 100% lossless extraction verification -> ER, KLD1, and PPL metrics
"""

import argparse
import json
import math
import os
import numpy as np
import torch

import lm
import utils
from lm_gpt2 import GPT2Backbone
from stego_algorithms import build_codec

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def resolve_lstm_checkpoint(dataset, load_epoch):
	if load_epoch is not None:
		return f"models/{dataset}-{load_epoch}.pkl"
	default_epochs = {"movie": 6, "news": 10, "tweet": 6}
	cand = f"models/{dataset}-{default_epochs[dataset]}.pkl"
	if os.path.exists(cand):
		return cand
	best_cand = f"models/{dataset}-best.pkl"
	if os.path.exists(best_cand):
		return best_cand
	return cand


class LSTMBackbone:
	"""Adapter giving the trained LSTM model the same step interface as GPT2Backbone."""

	def __init__(self, dataset="tweet", cell="lstm", word_drop=10, load_epoch=None, device=None):
		self.dataset = dataset
		self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
		data_path = f"data/{dataset}2020.txt"
		self.vocabulary = utils.Vocabulary(data_path, max_len=200, min_len=5, word_drop=word_drop)
		self.vocab_size = self.vocabulary.vocab_size
		self.bos_id = self.vocabulary.w2i["_BOS"]
		self.eos_id = self.vocabulary.w2i["_EOS"]
		self.pad_id = self.vocabulary.w2i["_PAD"]
		self.unk_id = self.vocabulary.w2i["_UNK"]
		self.blocked_ids = [self.pad_id, self.unk_id, self.bos_id, self.eos_id]

		self.model = lm.LM(
			cell=cell,
			vocab_size=self.vocab_size,
			embed_size=350,
			hidden_dim=512,
			num_layers=2,
			dropout_rate=0.0,
		).to(self.device)
		ckpt = resolve_lstm_checkpoint(dataset, load_epoch)
		self.model.load_state_dict(torch.load(ckpt, map_location=self.device))
		self.model.eval()

	@torch.no_grad()
	def probs_for_prefix(self, prefix_ids, allow_eos=True):
		x = torch.LongTensor([prefix_ids]).to(self.device)
		log_prob = self.model(x)
		prob = torch.exp(log_prob)[0, -1, :].clone()
		prob[self.pad_id] = 0.0
		prob[self.unk_id] = 0.0
		prob[self.bos_id] = 0.0
		if not allow_eos:
			prob[self.eos_id] = 0.0
		prob = prob / prob.sum()
		return prob

	@torch.no_grad()
	def sentence_perplexity(self, token_ids):
		seq = [self.bos_id] + list(token_ids) + [self.eos_id]
		x = torch.LongTensor([seq[:-1]]).to(self.device)
		log_probs = self.model(x)[0]
		target = torch.LongTensor(seq[1:]).to(self.device)
		nll = -log_probs.gather(1, target.unsqueeze(1)).squeeze(1).mean().item()
		return float(math.exp(min(nll, 50.0)))


def run_gpt2_method(backbone, method_name, codec, bit_stream, generate_num, min_len, max_len, kld1_sents, out_dir):
	os.makedirs(out_dir, exist_ok=True)
	bit_index = int(torch.randint(0, high=1000, size=(1,)).item())

	sentences_text = []
	sentences_bits = []
	ppls = []
	kld1_values = []

	while len(sentences_text) < generate_num:
		codec.reset()
		first_id, cache = backbone.sample_start_token()
		token_ids = [first_id]
		sent_bits = []
		sent_kls = []
		cur_bit_idx = bit_index
		measure_kl = len(sentences_text) < kld1_sents

		for _ in range(max_len - 1):
			probs = backbone.next_probs(token_ids[-1], cache)
			nxt_id, emb_bits, step_kl = codec.encode_step(
				probs, bit_stream, cur_bit_idx, compute_kld1=measure_kl
			)
			token_ids.append(nxt_id)
			sent_bits.append(emb_bits)
			cur_bit_idx += len(emb_bits)
			if step_kl is not None:
				sent_kls.append(step_kl)
			if backbone.is_sentence_end(token_ids, min_len=min_len, max_len=max_len):
				break

		if len(token_ids) < min_len:
			continue
		clean_text = backbone.decode_clean_if_roundtrip_exact(token_ids)
		if clean_text is None:
			continue

		sentences_text.append(clean_text)
		sentences_bits.append("".join(sent_bits))
		bit_index = cur_bit_idx
		ppls.append(backbone.sentence_perplexity(token_ids))
		if measure_kl and sent_kls:
			kld1_values.extend(sent_kls)

	txt_path = os.path.join(out_dir, f"{method_name}.txt")
	bit_path = os.path.join(out_dir, f"{method_name}.bit")
	with open(txt_path, "w", encoding="utf8") as f:
		for s in sentences_text:
			f.write(s + "\n")
	with open(bit_path, "w", encoding="utf8") as f:
		for b in sentences_bits:
			f.write(b + "\n")

	# Receiver lossless extraction directly from plain-text .txt
	matched = 0
	total_bits = 0
	er_list = []
	with open(txt_path, "r", encoding="utf8") as f:
		loaded_texts = [line.rstrip("\r\n") for line in f if line.strip()]

	for i, text in enumerate(loaded_texts):
		rec_token_ids = backbone.tokenizer.encode(text)
		codec.reset()
		cache = backbone.new_cache()
		_ = backbone.next_probs(backbone.bos_token_id, cache)
		rec_bits = []
		for t in range(1, len(rec_token_ids)):
			probs = backbone.next_probs(rec_token_ids[t - 1], cache)
			rec_bits.append(codec.decode_step(probs, rec_token_ids[t]))
		rec_str = "".join(rec_bits)
		if rec_str == sentences_bits[i]:
			matched += 1
		total_bits += len(sentences_bits[i])
		er_list.append(len(sentences_bits[i]) / max(len(rec_token_ids) - 1, 1))

	return {
		"sentences": len(loaded_texts),
		"exact_match_sentences": matched,
		"exact_match_rate": matched / max(len(loaded_texts), 1),
		"total_bits": total_bits,
		"er_mean": float(np.mean(er_list)),
		"er_std": float(np.std(er_list, ddof=1)) if len(er_list) > 1 else 0.0,
		"kld1": float(np.mean(kld1_values)) if kld1_values else 0.0,
		"ppl_mean": float(np.mean(ppls)),
		"sample_text": loaded_texts[0] if loaded_texts else "",
	}


def run_lstm_method(backbone, method_name, codec, bit_stream, generate_num, min_len, max_len, kld1_sents, out_dir):
	os.makedirs(out_dir, exist_ok=True)
	bit_index = int(torch.randint(0, high=1000, size=(1,)).item())

	sentences_text = []
	sentences_bits = []
	ppls = []
	kld1_values = []

	while len(sentences_text) < generate_num:
		codec.reset()
		p_start = backbone.probs_for_prefix([backbone.bos_id], allow_eos=False)
		first_id = int(torch.multinomial(p_start, 1).item())
		token_ids = [first_id]
		sent_bits = []
		sent_kls = []
		cur_bit_idx = bit_index
		measure_kl = len(sentences_text) < kld1_sents
		# Bins excludes _EOS from fixed bins, so stop at max_len or allow _EOS for non-bins
		allow_eos = not method_name.startswith("bins")

		for _ in range(max_len - 1):
			probs = backbone.probs_for_prefix([backbone.bos_id] + token_ids, allow_eos=allow_eos)
			nxt_id, emb_bits, step_kl = codec.encode_step(
				probs, bit_stream, cur_bit_idx, compute_kld1=measure_kl
			)
			if nxt_id == backbone.eos_id:
				break
			token_ids.append(nxt_id)
			sent_bits.append(emb_bits)
			cur_bit_idx += len(emb_bits)
			if step_kl is not None:
				sent_kls.append(step_kl)
			if not allow_eos and len(token_ids) >= min(max_len, 20):
				break

		if not (min_len <= len(token_ids) <= max_len):
			continue

		words = [backbone.vocabulary.i2w[tid] for tid in token_ids]
		sentences_text.append(" ".join(words))
		sentences_bits.append("".join(sent_bits))
		bit_index = cur_bit_idx
		ppls.append(backbone.sentence_perplexity(token_ids))
		if measure_kl and sent_kls:
			kld1_values.extend(sent_kls)

	txt_path = os.path.join(out_dir, f"{method_name}.txt")
	bit_path = os.path.join(out_dir, f"{method_name}.bit")
	with open(txt_path, "w", encoding="utf8") as f:
		for s in sentences_text:
			f.write(s + "\n")
	with open(bit_path, "w", encoding="utf8") as f:
		for b in sentences_bits:
			f.write(b + "\n")

	# Receiver lossless extraction
	matched = 0
	total_bits = 0
	er_list = []
	allow_eos = not method_name.startswith("bins")
	with open(txt_path, "r", encoding="utf8") as f:
		loaded_lines = [line.strip().split() for line in f if line.strip()]

	for i, words in enumerate(loaded_lines):
		rec_ids = [backbone.vocabulary.w2i[w] for w in words]
		codec.reset()
		rec_bits = []
		for t in range(1, len(rec_ids)):
			probs = backbone.probs_for_prefix([backbone.bos_id] + rec_ids[:t], allow_eos=allow_eos)
			rec_bits.append(codec.decode_step(probs, rec_ids[t]))
		rec_str = "".join(rec_bits)
		if rec_str == sentences_bits[i]:
			matched += 1
		total_bits += len(sentences_bits[i])
		er_list.append(len(sentences_bits[i]) / max(len(rec_ids) - 1, 1))

	return {
		"sentences": len(loaded_lines),
		"exact_match_sentences": matched,
		"exact_match_rate": matched / max(len(loaded_lines), 1),
		"total_bits": total_bits,
		"er_mean": float(np.mean(er_list)),
		"er_std": float(np.std(er_list, ddof=1)) if len(er_list) > 1 else 0.0,
		"kld1": float(np.mean(kld1_values)) if kld1_values else 0.0,
		"ppl_mean": float(np.mean(ppls)),
		"sample_text": " ".join(loaded_lines[0]) if loaded_lines else "",
	}


def print_summary_table(title, results):
	print(f"\n================ {title} ================")
	header = f"{'Method':<22} | {'Lossless Extract':<18} | {'ER (bits/tok)':<16} | {'KLD1 (bits)':<12} | {'PPL':<10}"
	print(header)
	print("-" * len(header))
	for name, r in results.items():
		ext_str = f"{r['exact_match_sentences']}/{r['sentences']} ({r['exact_match_rate']*100:.0f}%)"
		er_str = f"{r['er_mean']:.3f} ± {r['er_std']:.3f}"
		print(f"{name:<22} | {ext_str:<18} | {er_str:<16} | {r['kld1']:<12.4f} | {r['ppl_mean']:<10.2f}")
	print()


def ensure_gpt2_covertext(backbone, generate_num, min_len, max_len, out_dir):
	os.makedirs(out_dir, exist_ok=True)
	cov_path = os.path.join(out_dir, "cover.txt")
	existing = []
	if os.path.exists(cov_path):
		with open(cov_path, "r", encoding="utf8") as f:
			existing = [line.strip() for line in f if line.strip()]
	if len(existing) >= generate_num:
		return
	while len(existing) < generate_num:
		first_id, cache = backbone.sample_start_token()
		token_ids = [first_id]
		for _ in range(max_len - 1):
			probs = backbone.next_probs(token_ids[-1], cache)
			nxt_id = int(torch.multinomial(probs, 1).item())
			token_ids.append(nxt_id)
			if backbone.is_sentence_end(token_ids, min_len=min_len, max_len=max_len):
				break
		if len(token_ids) < min_len:
			continue
		clean_text = backbone.decode_clean_if_roundtrip_exact(token_ids)
		if clean_text is not None:
			existing.append(clean_text)
	with open(cov_path, "w", encoding="utf8") as f:
		for s in existing:
			f.write(s + "\n")
	print(f"Saved {len(existing)} natural GPT-2 cover sentences -> {cov_path}")


def main():
	parser = argparse.ArgumentParser(description="Benchmark ADG vs Bins / Huffman / Patient-Huffman / Arithmetic Coding on GPT-2 or LSTM")
	parser.add_argument("--backbone", type=str, default="gpt2", choices=["gpt2", "lstm"])
	parser.add_argument("--gpt2-model", type=str, default="gpt2")
	parser.add_argument("--dataset", type=str, default="tweet", choices=["movie", "news", "tweet"], help="Dataset when --backbone lstm")
	parser.add_argument("--word-drop", type=int, default=10)
	parser.add_argument("--load-epoch", type=str, default=None)
	parser.add_argument(
		"--methods",
		type=str,
		default="bins,huffman,patient-huffman,arithmetic,adg",
		help="Comma-separated list of methods from: bins,huffman,patient-huffman,arithmetic,adg",
	)
	parser.add_argument("--bins-b", type=int, default=3, help="Bits per token b for Bins (2^b bins)")
	parser.add_argument("--huffman-k", type=int, default=3, help="Top 2^k tokens for Huffman / Patient-Huffman")
	parser.add_argument("--patient-delta", type=float, default=1.5, help="KL threshold delta (bits) for Patient-Huffman")
	parser.add_argument("--arithmetic-h", type=int, default=200, help="Top-h truncation for Arithmetic Coding")
	parser.add_argument("--generate-num", type=int, default=50, help="Number of stego sentences per method")
	parser.add_argument("--kld1-sents", type=int, default=10, help="Sentences used to compute exact KLD1")
	parser.add_argument("--min-len", type=int, default=5)
	parser.add_argument("--max-len", type=int, default=35)
	parser.add_argument("--seed", type=int, default=42)
	args = parser.parse_args()

	torch.manual_seed(args.seed)
	np.random.seed(args.seed)

	with open("bit_stream/bit_stream.txt", "r", encoding="utf8") as f:
		bit_stream = f.read().strip()
	bit_stream = bit_stream + bit_stream

	method_list = [m.strip().lower() for m in args.methods.split(",") if m.strip()]

	if args.backbone == "gpt2":
		print(f"Loading GPT-2 backbone ({args.gpt2_model}) ...")
		backbone = GPT2Backbone(model_name=args.gpt2_model)
		out_dir = "stego/gpt2"
		ensure_gpt2_covertext(backbone, args.generate_num, args.min_len, args.max_len, out_dir)
		excluded = backbone.blocked_ids
		runner = run_gpt2_method
		title = f"GPT-2 ({args.gpt2_model}) Steganography Benchmark"
	else:
		print(f"Loading LSTM backbone (dataset={args.dataset}) ...")
		backbone = LSTMBackbone(dataset=args.dataset, word_drop=args.word_drop, load_epoch=args.load_epoch)
		out_dir = f"stego/{args.dataset}"
		excluded = backbone.blocked_ids
		runner = run_lstm_method
		title = f"LSTM ({args.dataset}) Steganography Benchmark"

	all_results = {}
	for m in method_list:
		codec = build_codec(
			m,
			k=args.huffman_k,
			delta=args.patient_delta,
			top_h=args.arithmetic_h,
			bins_b=args.bins_b,
			excluded_ids=excluded,
		)
		tag_map = {
			"bins": f"bins_b{args.bins_b}",
			"huffman": f"huffman_k{args.huffman_k}",
			"hc": f"huffman_k{args.huffman_k}",
			"patient-huffman": f"patient_hc_d{args.patient_delta:g}",
			"phc": f"patient_hc_d{args.patient_delta:g}",
			"arithmetic": f"arithmetic_h{args.arithmetic_h}",
			"ac": f"arithmetic_h{args.arithmetic_h}",
			"adg": "adg",
		}
		tag = tag_map.get(m, m)
		print(f"\n[RUN] Running [{tag}] ({args.generate_num} sentences) ...")
		res = runner(
			backbone=backbone,
			method_name=tag,
			codec=codec,
			bit_stream=bit_stream,
			generate_num=args.generate_num,
			min_len=args.min_len,
			max_len=args.max_len,
			kld1_sents=args.kld1_sents,
			out_dir=out_dir,
		)
		all_results[tag] = res
		print(
			f"[{tag}] Extract={res['exact_match_sentences']}/{res['sentences']} "
			f"| ER={res['er_mean']:.3f} bpp | KLD1={res['kld1']:.4f} | PPL={res['ppl_mean']:.2f}"
		)
		print(f"  Sample: {res['sample_text']}")

	print_summary_table(title, all_results)
	summary_path = os.path.join(out_dir, "benchmark_results.json")
	with open(summary_path, "w", encoding="utf8") as f:
		json.dump(all_results, f, indent=2)
	print(f"Saved detailed benchmark results -> {summary_path}")


if __name__ == "__main__":
	main()
