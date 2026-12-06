"""
Linguistic Steganalysis & Effective Embedding Rate Evaluation (Table 2 & Table 4 of ADG paper):
- Acc 1: FastText-based linguistic steganalysis (Yang et al., IEEE SPL 2019)
- Acc 2: TextCNN-based linguistic steganalysis (Yang et al., 2020b)
- Protocol: 10-fold stratified cross-validation between equal-sized covertext (0) and stegotext (1)
- EER 1 / EER 2 (Eq. 9): EER = 2 * (1 - max(Acc, 1 - Acc)) * ER
"""

import argparse
import collections
import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class FastTextSteganalyzer(nn.Module):
	"""FastText / FCN text steganalysis model (Yang et al., 2019) with unigram + bigram pooling."""

	def __init__(self, vocab_size, embed_size=128, dropout_rate=0.2):
		super().__init__()
		self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
		self.dropout = nn.Dropout(dropout_rate)
		self.classifier = nn.Linear(embed_size, 2)

	def forward(self, x):
		mask = (x != 0).float().unsqueeze(-1)
		emb = self.embedding(x) * mask
		lengths = mask.sum(dim=1).clamp(min=1.0)
		pooled = emb.sum(dim=1) / lengths
		return self.classifier(self.dropout(pooled))


class TextCNNSteganalyzer(nn.Module):
	"""TextCNN text steganalysis model (Yang et al., 2020b) matching lab reference implementation."""

	def __init__(self, vocab_size, embed_size=128, filter_num=128, filter_sizes=(3, 4, 5), dropout_rate=0.2):
		super().__init__()
		self.max_kernel = max(filter_sizes)
		self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
		self.convs = nn.ModuleList([nn.Conv1d(embed_size, filter_num, k) for k in filter_sizes])
		self.dropout = nn.Dropout(dropout_rate)
		self.classifier = nn.Linear(filter_num * len(filter_sizes), 2)

	def forward(self, x):
		if x.size(1) < self.max_kernel:
			x = nn.functional.pad(x, (0, self.max_kernel - x.size(1)), value=0)
		emb = self.embedding(x).permute(0, 2, 1)
		pooled = [torch.relu(conv(emb)).max(dim=2)[0] for conv in self.convs]
		cat = torch.cat(pooled, dim=1)
		return self.classifier(self.dropout(cat))


def compute_er(txt_path, bit_path, is_gpt2=False, gpt2_tokenizer=None):
	with open(txt_path, "r", encoding="utf8") as f:
		sentences = [line.rstrip("\r\n") for line in f if line.strip()]
	with open(bit_path, "r", encoding="utf8") as f:
		bits = [line.strip() for line in f]
	n = min(len(sentences), len(bits))
	ers = []
	for i in range(n):
		if is_gpt2 and gpt2_tokenizer is not None:
			tok_len = len(gpt2_tokenizer.encode(sentences[i]))
		else:
			tok_len = len(sentences[i].split())
		ers.append(len(bits[i]) / max(tok_len - 1, 1))
	return float(np.mean(ers))


import re


def effective_embedding_rate(er, acc):
	"""Equation (9) in Section 5.4: if Acc < 0.5, assign 1 - Acc to Acc; EER = 2 * (1 - Acc) * ER."""
	adj_acc = 1.0 - acc if acc < 0.5 else acc
	return float(2.0 * (1.0 - adj_acc) * er)


TOKEN_RE = re.compile(r"[a-z0-9']+|[.,!?;:\-\(\)\"]")


def _extract_features(sentence, max_len=40, add_bigrams=False):
	tokens = TOKEN_RE.findall(sentence.lower())[:max_len]
	if not tokens:
		return ["_UNK"]
	if not add_bigrams or len(tokens) < 2:
		return tokens
	bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
	return tokens + bigrams


def run_10fold_cv(
	cover_sentences,
	stego_sentences,
	model_type="fasttext",
	folds=10,
	epochs=20,
	batch_size=32,
	max_len=50,
	seed=42,
	device=None,
):
	device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
	rng = random.Random(seed)
	n = min(len(cover_sentences), len(stego_sentences))
	if n < folds:
		raise ValueError(f"Need at least {folds} samples per class for {folds}-fold CV, got {n}")

	cov = list(cover_sentences)
	stg = list(stego_sentences)
	rng.shuffle(cov)
	rng.shuffle(stg)
	cov = cov[:n]
	stg = stg[:n]

	use_bigrams = model_type == "fasttext"
	fold_sizes = [n // folds + (1 if i < (n % folds) else 0) for i in range(folds)]
	offsets = np.cumsum([0] + fold_sizes)

	fold_accuracies = []
	for fold in range(folds):
		lo, hi = int(offsets[fold]), int(offsets[fold + 1])
		tr_cov = cov[:lo] + cov[hi:]
		tr_stg = stg[:lo] + stg[hi:]
		te_cov = cov[lo:hi]
		te_stg = stg[lo:hi]

		# Hold out 10% of training fold as validation for early stopping / best-checkpoint selection
		val_k = max(1, len(tr_cov) // 10)
		val_cov, fit_cov = tr_cov[:val_k], tr_cov[val_k:]
		val_stg, fit_stg = tr_stg[:val_k], tr_stg[val_k:]

		fit_sents = fit_cov + fit_stg
		fit_labels = [0] * len(fit_cov) + [1] * len(fit_stg)
		val_sents = val_cov + val_stg
		val_labels = [0] * len(val_cov) + [1] * len(val_stg)
		te_sents = te_cov + te_stg
		te_labels = [0] * len(te_cov) + [1] * len(te_stg)

		# Build vocabulary strictly from fit_sents (zero leakage from val/test)
		feat_counter = collections.Counter()
		for s in fit_sents:
			feat_counter.update(_extract_features(s, max_len=max_len, add_bigrams=use_bigrams))
		w2i = {"_PAD": 0, "_UNK": 1}
		for tok, cnt in feat_counter.items():
			if cnt >= 2:
				w2i[tok] = len(w2i)

		def encode_batch(sents):
			seqs = [
				[w2i.get(tok, 1) for tok in _extract_features(s, max_len=max_len, add_bigrams=use_bigrams)]
				for s in sents
			]
			pad_len = max(max(len(seq) for seq in seqs), 5)
			return torch.tensor([seq + [0] * (pad_len - len(seq)) for seq in seqs], dtype=torch.long, device=device)

		X_fit = encode_batch(fit_sents)
		y_fit = torch.tensor(fit_labels, dtype=torch.long, device=device)
		X_val = encode_batch(val_sents)
		y_val = torch.tensor(val_labels, dtype=torch.long, device=device)
		X_te = encode_batch(te_sents)
		y_te = torch.tensor(te_labels, dtype=torch.long, device=device)

		torch.manual_seed(seed + fold)
		if model_type == "fasttext":
			model = FastTextSteganalyzer(len(w2i), embed_size=128, dropout_rate=0.2).to(device)
			lr = 0.003
		else:
			model = TextCNNSteganalyzer(len(w2i), embed_size=128, filter_num=128, filter_sizes=(3, 4, 5), dropout_rate=0.2).to(device)
			lr = 0.001

		optimizer = optim.Adam(model.parameters(), lr=lr)
		criterion = nn.CrossEntropyLoss()

		best_val_loss = float("inf")
		best_state = None
		for _ in range(epochs):
			model.train()
			perm = torch.randperm(len(X_fit), device=device)
			for b in range(0, len(X_fit), batch_size):
				idx = perm[b : b + batch_size]
				optimizer.zero_grad()
				logits = model(X_fit[idx])
				loss = criterion(logits, y_fit[idx])
				loss.backward()
				optimizer.step()

			model.eval()
			with torch.no_grad():
				val_loss = criterion(model(X_val), y_val).item()
				if val_loss < best_val_loss:
					best_val_loss = val_loss
					best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

		if best_state is not None:
			model.load_state_dict(best_state)
		model.eval()
		with torch.no_grad():
			preds = model(X_te).argmax(dim=1)
			acc = (preds == y_te).float().mean().item()
			fold_accuracies.append(acc)

	return float(np.mean(fold_accuracies)), float(np.std(fold_accuracies))


def load_cover_sentences(dataset, stego_root, data_root):
	if dataset == "gpt2":
		cov_path = os.path.join(stego_root, "gpt2", "cover.txt")
		if not os.path.exists(cov_path):
			return []
		with open(cov_path, "r", encoding="utf8") as f:
			return [line.strip() for line in f if line.strip()]
	else:
		test_path = os.path.join(data_root, f"test_{dataset}")
		if not os.path.exists(test_path):
			return []
		with open(test_path, "r", encoding="utf8") as f:
			return [line.strip() for line in f if 5 <= len(line.strip().split()) <= 200]


def print_paper_tables(results):
	method_order = ["bins_b3", "huffman_k3", "patient_hc_d1.5", "arithmetic_h200", "adg"]
	datasets = [d for d in ["movie", "news", "tweet"] if d in results]

	if datasets:
		print("\n==================== Table 2: Results of ER, Acc 1 (FastText) and Acc 2 (TextCNN) ====================")
		hdr = f"{'METHOD':<20}" + "".join(f" | {ds.upper() + ' ER':>10} {'Acc 1':>7} {'Acc 2':>7}" for ds in datasets)
		print(hdr)
		print("-" * len(hdr))
		all_methods = []
		for m in method_order:
			if any(m in results[d] for d in datasets):
				all_methods.append(m)
		for d in datasets:
			for m in results[d]:
				if m not in all_methods:
					all_methods.append(m)
		for m in all_methods:
			row = f"{m:<20}"
			for ds in datasets:
				if m in results[ds]:
					r = results[ds][m]
					row += f" | {r['er']:>10.3f} {r['acc1']:>7.3f} {r['acc2']:>7.3f}"
				else:
					row += f" | {'-':>10} {'-':>7} {'-':>7}"
			print(row)

		print("\n==================== Table 4: Results of ER, EER 1 (FastText) and EER 2 (TextCNN) ====================")
		hdr4 = f"{'METHOD':<20}" + "".join(f" | {ds.upper() + ' ER':>10} {'EER 1':>7} {'EER 2':>7}" for ds in datasets)
		print(hdr4)
		print("-" * len(hdr4))
		for m in all_methods:
			row = f"{m:<20}"
			for ds in datasets:
				if m in results[ds]:
					r = results[ds][m]
					row += f" | {r['er']:>10.3f} {r['eer1']:>7.3f} {r['eer2']:>7.3f}"
				else:
					row += f" | {'-':>10} {'-':>7} {'-':>7}"
			print(row)

	if "gpt2" in results and results["gpt2"]:
		print("\n==================== GPT-2 Backbone: Table 2 & Table 4 (vs Natural GPT-2 Covertext) ===================")
		hdr_g = f"{'METHOD':<20} | {'ER':>8} | {'Acc 1':>7} | {'Acc 2':>7} | {'EER 1':>7} | {'EER 2':>7}"
		print(hdr_g)
		print("-" * len(hdr_g))
		for m in method_order + [k for k in results["gpt2"] if k not in method_order]:
			if m in results["gpt2"]:
				r = results["gpt2"][m]
				print(
					f"{m:<20} | {r['er']:>8.3f} | {r['acc1']:>7.3f} | {r['acc2']:>7.3f} "
					f"| {r['eer1']:>7.3f} | {r['eer2']:>7.3f}"
				)
	print()


def main():
	parser = argparse.ArgumentParser(description="Run 10-fold CV FastText (Acc 1) & TextCNN (Acc 2) steganalysis and compute EER 1 / EER 2")
	parser.add_argument("--datasets", type=str, default="movie,news,tweet,gpt2")
	parser.add_argument("--folds", type=int, default=10)
	parser.add_argument("--epochs", type=int, default=20)
	parser.add_argument("--max-samples", type=int, default=200, help="Max stego/cover pairs per method")
	parser.add_argument("--seed", type=int, default=42)
	args = parser.parse_args()

	here = os.path.dirname(os.path.abspath(__file__))
	repo_root = os.path.abspath(os.path.join(here, "../.."))
	stego_root = os.path.join(repo_root, "stego")
	data_root = os.path.join(repo_root, "data")

	gpt2_tok = None
	target_datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
	if "gpt2" in target_datasets and os.path.exists(os.path.join(stego_root, "gpt2")):
		from transformers import GPT2Tokenizer
		gpt2_tok = GPT2Tokenizer.from_pretrained("gpt2")

	results = {}
	for ds in target_datasets:
		stego_dir = os.path.join(stego_root, ds)
		if not os.path.exists(stego_dir):
			continue
		cover_sents = load_cover_sentences(ds, stego_root, data_root)
		if len(cover_sents) < args.folds:
			print(f"[SKIP] {ds}: insufficient cover sentences ({len(cover_sents)})")
			continue

		results[ds] = {}
		txt_files = sorted(f for f in os.listdir(stego_dir) if f.endswith(".txt") and f != "cover.txt")
		for fname in txt_files:
			stem = fname[:-4]
			txt_path = os.path.join(stego_dir, fname)
			bit_path = os.path.join(stego_dir, stem + ".bit")
			if not os.path.exists(bit_path):
				continue

			with open(txt_path, "r", encoding="utf8") as f:
				stego_sents = [line.strip() for line in f if line.strip()]
			if len(stego_sents) < args.folds:
				continue
			if args.max_samples > 0:
				stego_sents = stego_sents[: args.max_samples]

			er = compute_er(txt_path, bit_path, is_gpt2=(ds == "gpt2"), gpt2_tokenizer=gpt2_tok)
			acc1, std1 = run_10fold_cv(
				cover_sents, stego_sents, model_type="fasttext", folds=args.folds, epochs=args.epochs, seed=args.seed
			)
			acc2, std2 = run_10fold_cv(
				cover_sents, stego_sents, model_type="textcnn", folds=args.folds, epochs=args.epochs, seed=args.seed
			)
			eer1 = effective_embedding_rate(er, acc1)
			eer2 = effective_embedding_rate(er, acc2)

			results[ds][stem] = {
				"num_pairs": min(len(cover_sents), len(stego_sents)),
				"er": er,
				"acc1": acc1,
				"acc1_std": std1,
				"acc2": acc2,
				"acc2_std": std2,
				"eer1": eer1,
				"eer2": eer2,
			}
			print(
				f"[{ds} | {stem:<16}] N={results[ds][stem]['num_pairs']} | ER={er:.3f} "
				f"| Acc1={acc1:.3f} | Acc2={acc2:.3f} | EER1={eer1:.3f} | EER2={eer2:.3f}"
			)

	out_path = os.path.join(here, "steganalysis.json")
	with open(out_path, "w", encoding="utf8") as f:
		json.dump(results, f, indent=2)
	print_paper_tables(results)
	print(f"Saved Table 2 & Table 4 steganalysis results -> {out_path}")


if __name__ == "__main__":
	main()
