import argparse
import os
import torch

import utils
import lm

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def int2bits(inp, num_bits):
	if num_bits == 0:
		return []
	strlist = ('{0:0%db}' % num_bits).format(inp)
	return [int(strval) for strval in reversed(strlist)]


def near(alist, anum):
	up = len(alist) - 1
	if up == 0:
		return 0
	bottom = 0
	while up - bottom > 1:
		index = int((up + bottom) / 2)
		if alist[index] < anum:
			up = index
		elif alist[index] > anum:
			bottom = index
		else:
			return index
	if up - bottom == 1:
		if alist[bottom] - anum < anum - up:
			index = bottom
		else:
			index = up
	return index


def resolve_checkpoint(dataset, load_epoch):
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


def extract_sentence_bits(model, vocabulary, words, device):
	"""Inverse ADG grouping extraction (Section 4.3 of the paper)."""
	extracted = []
	first_id = vocabulary.w2i.get(words[0], vocabulary.w2i["_UNK"])
	x = torch.LongTensor([[vocabulary.w2i["_BOS"], first_id]]).to(device)

	for word in words[1:]:
		target_idx = vocabulary.w2i[word]
		log_prob = model(x)
		prob = torch.exp(log_prob)[:, -1, :].reshape(-1)
		prob[1] = 0
		prob = prob / prob.sum()
		prob, indices = prob.sort(descending=True)

		while prob[0] <= 0.5:
			bit = 1
			while (1 / 2 ** (bit + 1)) > prob[0]:
				bit += 1
			mean = 1 / 2 ** bit

			prob = prob.tolist()
			indices = indices.tolist()
			result = [[[], []] for _ in range(2 ** bit)]
			for i in range(2 ** bit - 1):
				result[i][0].append(prob[0])
				result[i][1].append(indices[0])
				del prob[0]
				del indices[0]
				while sum(result[i][0]) < mean:
					delta = mean - sum(result[i][0])
					index = near(prob, delta)
					if prob[index] - delta < delta:
						result[i][0].append(prob[index])
						result[i][1].append(indices[index])
						del prob[index]
						del indices[index]
					else:
						break
				mean = sum(prob) / (2 ** bit - i - 1)
			result[2 ** bit - 1][0].extend(prob)
			result[2 ** bit - 1][1].extend(indices)

			group_idx = None
			for g in range(2 ** bit):
				if target_idx in result[g][1]:
					group_idx = g
					break
			if group_idx is None:
				raise ValueError(f"Token {word!r} (id={target_idx}) not found in any ADG group")

			extracted.extend(str(b) for b in int2bits(group_idx, bit))
			prob = torch.FloatTensor(result[group_idx][0]).to(device)
			indices = torch.LongTensor(result[group_idx][1]).to(device)
			prob = prob / prob.sum()
			prob, order = prob.sort(descending=True)
			indices = indices[order]

		x = torch.cat([x, torch.LongTensor([[target_idx]]).to(device)], dim=1)

	return "".join(extracted)


def main():
	parser = argparse.ArgumentParser(description="Extract secret bits from ADG stegotext and verify lossless recovery")
	parser.add_argument("--cell", type=str, default="lstm", choices=["rnn", "gru", "lstm"])
	parser.add_argument("--dataset", type=str, default="all", choices=["movie", "news", "tweet", "all"])
	parser.add_argument("--word-drop", type=int, default=10)
	parser.add_argument("--load-epoch", type=str, default=None)
	parser.add_argument("--limit", type=int, default=100, help="Number of sentences to verify (0 for all)")
	args = parser.parse_args()

	datasets = ["movie", "news", "tweet"] if args.dataset == "all" else [args.dataset]
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	for ds in datasets:
		stego_txt = f"stego/{ds}/adg.txt"
		stego_bit = f"stego/{ds}/adg.bit"
		if not os.path.exists(stego_txt) or not os.path.exists(stego_bit):
			continue

		vocabulary = utils.Vocabulary(f"data/{ds}2020.txt", max_len=200, min_len=5, word_drop=args.word_drop)
		model = lm.LM(
			cell=args.cell,
			vocab_size=vocabulary.vocab_size,
			embed_size=350,
			hidden_dim=512,
			num_layers=2,
			dropout_rate=0.0,
		).to(device)
		ckpt = resolve_checkpoint(ds, args.load_epoch)
		model.load_state_dict(torch.load(ckpt, map_location=device))
		model.eval()

		with open(stego_txt, "r", encoding="utf8") as f:
			sentences = [line.strip().split() for line in f if line.strip()]
		with open(stego_bit, "r", encoding="utf8") as f:
			gt_bits = [line.strip() for line in f]

		n = len(sentences) if args.limit <= 0 else min(args.limit, len(sentences))
		matched = 0
		total_bits = 0
		with torch.no_grad():
			for i in range(n):
				rec_bits = extract_sentence_bits(model, vocabulary, sentences[i], device)
				total_bits += len(gt_bits[i])
				if rec_bits == gt_bits[i]:
					matched += 1
		print(f"[{ds}] Verified {matched}/{n} sentences (100% lossless bit match: {matched == n}, total bits={total_bits})")


if __name__ == "__main__":
	main()
