import torch

import utils
import lm

import argparse
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


# e.g. [0, 1, 1, 1] looks like 1110=14
def bits2int(bits):
	res = 0
	for i, bit in enumerate(bits):
		res += bit*(2**i)
	return res


def int2bits(inp, num_bits):
	if num_bits == 0:
		return []
	strlist = ('{0:0%db}'%num_bits).format(inp)
	return [int(strval) for strval in reversed(strlist)]


def near(alist, anum):
	up = len(alist) - 1
	if up == 0:
		return 0
	bottom = 0
	while up - bottom > 1:
		index = int((up + bottom)/2)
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


def parse_args():
	parser = argparse.ArgumentParser(description="Generate stegotext using ADG")
	parser.add_argument("--cell", type=str, default="lstm", choices=["rnn", "gru", "lstm"])
	parser.add_argument("--dataset", type=str, default="tweet", choices=["movie", "news", "tweet"])
	parser.add_argument("--word-drop", type=int, default=10)
	parser.add_argument("--generate-num", type=int, default=1000)
	parser.add_argument("--load-epoch", type=str, default=None, help="Checkpoint epoch or 'best'")
	return parser.parse_args()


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


def main():
	args = parse_args()
	# ======================
	# hyper-parameters
	# ======================'
	CELL = args.cell                # rnn, gru, lstm
	DATASET = args.dataset			# movie, news, tweet
	WORD_DROP = args.word_drop
	MIN_LEN = 5
	MAX_LEN = 200
	EMBED_SIZE = 350
	HIDDEN_DIM = 512
	NUM_LAYERS = 2
	DROPOUT_RATE = 0.0
	MAX_GENERATE_LENGTH = 200
	GENERATE_NUM = args.generate_num
	CKPT_PATH = resolve_checkpoint(DATASET, args.load_epoch)

	all_var = locals()
	print()
	for var in all_var:
		if var not in ["var_name", "args"]:
			print("{0:15}   ".format(var), all_var[var])
	print()

	# ======================
	# 数据
	# ======================
	data_path = 'data/' + DATASET + '2020.txt'
	vocabulary = utils.Vocabulary(
		data_path,
		max_len=MAX_LEN,
		min_len=MIN_LEN,
		word_drop=WORD_DROP
	)

	# ======================
	# building model
	# ======================
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	print(device)
	model = lm.LM(
		cell=CELL,
		vocab_size=vocabulary.vocab_size,
		embed_size=EMBED_SIZE,
		hidden_dim=HIDDEN_DIM,
		num_layers=NUM_LAYERS,
		dropout_rate=DROPOUT_RATE
	)
	model.to(device)
	total_params = sum(p.numel() for p in model.parameters())
	print("Total params: {:d}".format(total_params))
	total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
	print("Trainable params: {:d}".format(total_trainable_params))
	model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
	print('checkpoint loaded:', CKPT_PATH)
	print()

	# ======================
	# starting steganography
	# ======================
	os.makedirs('stego/' + DATASET, exist_ok=True)
	# read bit streams
	with open('bit_stream/bit_stream.txt', 'r', encoding='utf8') as f:
		bit_stream = f.read().strip()
		bit_stream += bit_stream
	bit_index = int(torch.randint(0, high=1000, size=(1,)))

	model.eval()
	with torch.no_grad():
			stega_text = []
			stega_bits = []
			while len(stega_text) < GENERATE_NUM:
				print(len(stega_text))
				stega_sentence = []
				stega_bit = ''
				x = torch.LongTensor([[vocabulary.w2i['_BOS']]]).to(device)
				samp = model.sample(x)
				stega_sentence.append(vocabulary.i2w[samp.reshape(-1).cpu().numpy()[0]])
				x = torch.cat([x, samp], dim=1)

				for i in range(MAX_GENERATE_LENGTH - 1):
					if '_EOS' in stega_sentence:
						break
					# conditional probability distribution
					log_prob = model(x)
					prob = torch.exp(log_prob)[:, -1, :].reshape(-1)
					prob[1] = 0                             # set unk to zero
					prob = prob / prob.sum()
					prob, indices = prob.sort(descending=True)
					# start recursion
					bit_tmp = 0
					while prob[0] <= 0.5:
						# embedding bit
						bit = 1
						while (1 / 2 ** (bit + 1)) > prob[0]:
							bit += 1
						mean = 1 / 2 ** bit
						# dp
						prob = prob.tolist()
						indices = indices.tolist()
						result = []
						for i in range(2 ** bit):
							result.append([[], []])
						for i in range(2 ** bit - 1):
							result[i][0].append(prob[0])
							result[i][1].append(indices[0])
							del (prob[0])
							del (indices[0])
							while sum(result[i][0]) < mean:
								delta = mean - sum(result[i][0])
								index = near(prob, delta)
								if prob[index] - delta < delta:
									result[i][0].append(prob[index])
									result[i][1].append(indices[index])
									del (prob[index])
									del (indices[index])
								else:
									break
							mean = sum(prob) / (2 ** bit - i - 1)
						result[2 ** bit - 1][0].extend(prob)
						result[2 ** bit - 1][1].extend(indices)
						# read secret message
						bit_embed = [int(_) for _ in bit_stream[bit_index + bit_tmp:bit_index + bit_tmp + bit]]
						int_embed = bits2int(bit_embed)
						# updating
						prob = torch.FloatTensor(result[int_embed][0]).to(device)
						indices = torch.LongTensor(result[int_embed][1]).to(device)
						prob = prob / prob.sum()
						prob, _ = prob.sort(descending=True)
						indices = indices[_]
						bit_tmp += bit

					# terminate
					gen = int(indices[int(torch.multinomial(prob, 1))])
					stega_sentence += [vocabulary.i2w[gen]]

					if vocabulary.i2w[gen] == '_EOS':
						break
					x = torch.cat([x, torch.LongTensor([[gen]]).to(device)], dim=1).to(device)
					stega_bit += bit_stream[bit_index:bit_index + bit_tmp]
					bit_index += bit_tmp

				# check
				if '_EOS' in stega_sentence:
					stega_sentence.remove('_EOS')
				if (len(stega_sentence) <= MAX_LEN) and (len(stega_sentence) >= MIN_LEN):
					stega_text.append(stega_sentence)
					stega_bits.append(stega_bit)

			# write files
			with open('stego/' + DATASET + '/adg.txt', 'w', encoding='utf8') as f:
				for sentence in stega_text:
					f.write(' '.join(sentence) + '\n')
			with open('stego/' + DATASET + '/adg.bit', 'w', encoding='utf8') as f:
				for bits in stega_bits:
					f.write(bits + '\n')


if __name__ == '__main__':
	main()
