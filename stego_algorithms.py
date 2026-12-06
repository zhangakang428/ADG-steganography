"""
Unified steganographic coding algorithms (embedding, lossless extraction, and exact KLD1):
- ADG (Zhang et al., ACL-IJCNLP 2021 Findings)
- Huffman Coding (Yang et al., TIFS 2019 / RNN-Stega)
- Patient-Huffman (Dai & Cai, ACL 2019)
- Arithmetic Coding (Ziegler et al., EMNLP 2019 / Neural Linguistic Steganography)
- Bins (Fang et al., ACL 2017)
"""

import collections
import heapq
import numpy as np
import torch


def bits2int(bits):
	res = 0
	for i, bit in enumerate(bits):
		res += int(bit) * (2 ** i)
	return res


def int2bits_str(inp, num_bits):
	if num_bits == 0:
		return ""
	strlist = ("{0:0%db}" % num_bits).format(inp)
	return "".join(reversed(strlist))


def near(alist, anum):
	up = len(alist) - 1
	if up <= 0:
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


def kl_divergence_bits(q_np, p_np):
	"""Compute D_KL(q || p) in bits, matching measure/kld1/measure_kld1.py."""
	mask = q_np > 0
	if not np.any(mask):
		return 0.0
	p_safe = np.maximum(p_np[mask], 1e-30)
	return float(np.sum(q_np[mask] * (np.log2(q_np[mask]) - np.log2(p_safe))))


def _deterministic_top_tokens(p_np, top_n=None):
	"""Sort positive-probability tokens deterministically by (-prob, token_id)."""
	pos_ids = np.flatnonzero(p_np > 0)
	# lexsort sorts by last key primary: (-p_np[pos_ids], pos_ids) -> pass (pos_ids, -p_np[pos_ids])
	order = np.lexsort((pos_ids, -p_np[pos_ids]))
	sorted_ids = pos_ids[order]
	if top_n is not None and len(sorted_ids) > top_n:
		sorted_ids = sorted_ids[:top_n]
	return p_np[sorted_ids], sorted_ids


class BaseStegoCodec:
	def reset(self):
		"""Reset per-sentence state (used by stateful codecs such as Arithmetic Coding)."""
		pass

	def encode_step(self, prob_tensor, bit_stream, bit_index, compute_kld1=False):
		raise NotImplementedError

	def decode_step(self, prob_tensor, token_id):
		raise NotImplementedError


class ADGCodec(BaseStegoCodec):
	"""Adaptive Dynamic Grouping (Zhang et al., ACL 2021)."""

	def __init__(self, kld1_min_branch_mass=0.002):
		self.kld1_min_branch_mass = kld1_min_branch_mass

	@staticmethod
	def _group_once(prob_list, indices_list):
		bit = 1
		while (1.0 / (2 ** (bit + 1))) > prob_list[0]:
			bit += 1
		mean = 1.0 / (2 ** bit)
		u = 2 ** bit
		rem_sum = sum(prob_list)
		result = [[[], []] for _ in range(u)]
		for i in range(u - 1):
			if not prob_list:
				break
			p0 = prob_list.pop(0)
			id0 = indices_list.pop(0)
			result[i][0].append(p0)
			result[i][1].append(id0)
			cur_sum = p0
			rem_sum -= p0
			while cur_sum < mean and len(prob_list) > 0:
				delta = mean - cur_sum
				index = near(prob_list, delta)
				pv = prob_list[index]
				if pv - delta < delta:
					result[i][0].append(pv)
					result[i][1].append(indices_list[index])
					cur_sum += pv
					rem_sum -= pv
					del prob_list[index]
					del indices_list[index]
				else:
					break
			if len(prob_list) > 0:
				mean = max(rem_sum, 0.0) / (u - i - 1)
		result[u - 1][0].extend(prob_list)
		result[u - 1][1].extend(indices_list)
		return bit, result

	def implicit_q(self, p_np):
		q = np.zeros_like(p_np, dtype=np.float64)
		p_pos, idx_pos = _deterministic_top_tokens(p_np)
		if len(p_pos) == 0:
			return q
		p_pos = p_pos / p_pos.sum()

		queue = collections.deque()
		queue.append((p_pos, idx_pos, 0))
		while queue:
			sub_p, sub_idx, depth = queue.popleft()
			if len(sub_p) == 0:
				continue
			sub_p = sub_p / sub_p.sum()
			branch_mass = 0.5 ** depth
			if sub_p[0] > 0.5 or branch_mass < self.kld1_min_branch_mass:
				q[sub_idx] += sub_p * branch_mass
				continue
			bit, groups = self._group_once(sub_p.tolist(), sub_idx.tolist())
			for g_probs, g_ids in groups:
				if not g_ids:
					continue
				gp = np.array(g_probs, dtype=np.float64)
				gi = np.array(g_ids, dtype=np.int64)
				order = np.lexsort((gi, -gp))
				queue.append((gp[order], gi[order], depth + bit))
		if q.sum() > 0:
			q = q / q.sum()
		return q

	def encode_step(self, prob_tensor, bit_stream, bit_index, compute_kld1=False):
		p_np = prob_tensor.detach().cpu().numpy().astype(np.float64)
		p_np = p_np / p_np.sum()
		step_kl = kl_divergence_bits(self.implicit_q(p_np), p_np) if compute_kld1 else None

		cur_p, cur_idx = _deterministic_top_tokens(p_np)
		cur_p = cur_p / cur_p.sum()
		bit_tmp = 0
		while len(cur_p) > 0 and cur_p[0] <= 0.5:
			bit, result = self._group_once(cur_p.tolist(), cur_idx.tolist())
			bit_slice = bit_stream[bit_index + bit_tmp : bit_index + bit_tmp + bit]
			int_embed = bits2int(bit_slice)
			# Guard empty rare bucket by falling back to non-empty bucket
			while len(result[int_embed][1]) == 0:
				int_embed = (int_embed - 1) % len(result)
			gp = np.array(result[int_embed][0], dtype=np.float64)
			gi = np.array(result[int_embed][1], dtype=np.int64)
			gp = gp / gp.sum()
			order = np.lexsort((gi, -gp))
			cur_p, cur_idx = gp[order], gi[order]
			bit_tmp += bit

		chosen_local = int(torch.multinomial(torch.from_numpy(cur_p).float(), 1).item())
		token_id = int(cur_idx[chosen_local])
		embedded_bits = bit_stream[bit_index : bit_index + bit_tmp]
		return token_id, embedded_bits, step_kl

	def decode_step(self, prob_tensor, token_id):
		p_np = prob_tensor.detach().cpu().numpy().astype(np.float64)
		p_np = p_np / p_np.sum()
		cur_p, cur_idx = _deterministic_top_tokens(p_np)
		cur_p = cur_p / cur_p.sum()
		extracted = []

		while len(cur_p) > 0 and cur_p[0] <= 0.5:
			bit, result = self._group_once(cur_p.tolist(), cur_idx.tolist())
			group_idx = None
			for g in range(len(result)):
				if token_id in result[g][1]:
					group_idx = g
					break
			if group_idx is None:
				raise ValueError(f"Token id {token_id} not found in any ADG group during extraction")
			extracted.append(int2bits_str(group_idx, bit))
			gp = np.array(result[group_idx][0], dtype=np.float64)
			gi = np.array(result[group_idx][1], dtype=np.int64)
			gp = gp / gp.sum()
			order = np.lexsort((gi, -gp))
			cur_p, cur_idx = gp[order], gi[order]

		return "".join(extracted)


class HuffmanCodec(BaseStegoCodec):
	"""Huffman Coding Steganography (Yang et al., 2018a / RNN-Stega)."""

	def __init__(self, k=3):
		assert k >= 1
		self.k = k
		self.top_k = 2 ** k

	def _build_tree(self, p_np):
		p_top, idx_top = _deterministic_top_tokens(p_np, top_n=self.top_k)
		if len(idx_top) == 0:
			raise ValueError("No positive-probability tokens available for Huffman tree")
		if len(idx_top) == 1:
			return int(idx_top[0]), {int(idx_top[0]): ""}

		p_top = p_top / p_top.sum()
		heap = [(float(p_top[i]), i, int(idx_top[i])) for i in range(len(idx_top))]
		heapq.heapify(heap)
		next_order = len(idx_top)
		while len(heap) > 1:
			w1, o1, n1 = heapq.heappop(heap)
			w2, o2, n2 = heapq.heappop(heap)
			heapq.heappush(heap, (w1 + w2, next_order, (n1, n2)))
			next_order += 1

		root = heap[0][2]
		codebook = {}

		def _traverse(node, prefix):
			if isinstance(node, int):
				codebook[node] = prefix
			else:
				_traverse(node[0], prefix + "0")
				_traverse(node[1], prefix + "1")

		_traverse(root, "")
		return root, codebook

	def _implicit_q_from_codebook(self, p_np, codebook):
		q = np.zeros_like(p_np, dtype=np.float64)
		for tok_id, code in codebook.items():
			q[tok_id] = 0.5 ** len(code)
		return q

	def encode_step(self, prob_tensor, bit_stream, bit_index, compute_kld1=False):
		p_np = prob_tensor.detach().cpu().numpy().astype(np.float64)
		p_np = p_np / p_np.sum()
		root, codebook = self._build_tree(p_np)
		step_kl = (
			kl_divergence_bits(self._implicit_q_from_codebook(p_np, codebook), p_np)
			if compute_kld1
			else None
		)

		node = root
		consumed = 0
		while not isinstance(node, int):
			b = bit_stream[bit_index + consumed]
			node = node[0] if b == "0" else node[1]
			consumed += 1
		return node, bit_stream[bit_index : bit_index + consumed], step_kl

	def decode_step(self, prob_tensor, token_id):
		p_np = prob_tensor.detach().cpu().numpy().astype(np.float64)
		p_np = p_np / p_np.sum()
		_, codebook = self._build_tree(p_np)
		if token_id not in codebook:
			raise ValueError(f"Token id {token_id} not in top-{self.top_k} Huffman tree")
		return codebook[token_id]


class PatientHuffmanCodec(HuffmanCodec):
	"""Patient-Huffman Steganography (Dai & Cai, ACL 2019)."""

	def __init__(self, k=3, delta=1.5):
		super().__init__(k=k)
		self.delta = float(delta)

	def encode_step(self, prob_tensor, bit_stream, bit_index, compute_kld1=False):
		p_np = prob_tensor.detach().cpu().numpy().astype(np.float64)
		p_np = p_np / p_np.sum()
		root, codebook = self._build_tree(p_np)
		q_hc = self._implicit_q_from_codebook(p_np, codebook)
		distortion = kl_divergence_bits(q_hc, p_np)

		if distortion < self.delta:
			node = root
			consumed = 0
			while not isinstance(node, int):
				b = bit_stream[bit_index + consumed]
				node = node[0] if b == "0" else node[1]
				consumed += 1
			return node, bit_stream[bit_index : bit_index + consumed], (distortion if compute_kld1 else None)
		else:
			# Exceeds distortion threshold: sample normally from p_LM without embedding bits
			tok_id = int(torch.multinomial(torch.from_numpy(p_np).float(), 1).item())
			return tok_id, "", (0.0 if compute_kld1 else None)

	def decode_step(self, prob_tensor, token_id):
		p_np = prob_tensor.detach().cpu().numpy().astype(np.float64)
		p_np = p_np / p_np.sum()
		_, codebook = self._build_tree(p_np)
		q_hc = self._implicit_q_from_codebook(p_np, codebook)
		distortion = kl_divergence_bits(q_hc, p_np)
		if distortion < self.delta:
			if token_id not in codebook:
				raise ValueError(f"Token id {token_id} not in Patient-Huffman tree when distortion={distortion:.4f} < {self.delta}")
			return codebook[token_id]
		return ""


class ArithmeticCodec(BaseStegoCodec):
	"""Arithmetic Coding Steganography (Ziegler et al., EMNLP 2019)."""

	def __init__(self, top_h=200, precision=32):
		self.top_h = int(top_h)
		self.precision = int(precision)
		self.full_range = 1 << self.precision
		self.msb_mask = 1 << (self.precision - 1)
		self.full_mask = self.full_range - 1
		self.min_range = max(1 << 16, self.top_h * 4)
		self.reset()

	def reset(self):
		self.low = 0
		self.high = self.full_range

	def _subdivide(self, p_np):
		if self.high - self.low < self.min_range:
			self.low = 0
			self.high = self.full_range
		cur_range = self.high - self.low

		p_top, idx_top = _deterministic_top_tokens(p_np, top_n=self.top_h)
		m = len(idx_top)
		if m == 0:
			raise ValueError("No positive-probability tokens available for Arithmetic Coding")
		p_top = p_top / p_top.sum()

		widths = np.floor(p_top * (cur_range - m)).astype(np.int64) + 1
		widths[0] += cur_range - int(widths.sum())
		cum = np.concatenate(([0], np.cumsum(widths)))
		return cur_range, idx_top, widths, cum

	def _shift_common_msbs(self):
		emitted = []
		while ((self.low ^ (self.high - 1)) & self.msb_mask) == 0:
			bit = (self.low >> (self.precision - 1)) & 1
			emitted.append(str(bit))
			self.low = (self.low << 1) & self.full_mask
			self.high = (((self.high - 1) << 1) & self.full_mask) + 1
		return "".join(emitted)

	def encode_step(self, prob_tensor, bit_stream, bit_index, compute_kld1=False):
		p_np = prob_tensor.detach().cpu().numpy().astype(np.float64)
		p_np = p_np / p_np.sum()
		cur_range, idx_top, widths, cum = self._subdivide(p_np)

		step_kl = None
		if compute_kld1:
			q = np.zeros_like(p_np, dtype=np.float64)
			q[idx_top] = widths.astype(np.float64) / float(cur_range)
			step_kl = kl_divergence_bits(q, p_np)

		bits_window = bit_stream[bit_index : bit_index + self.precision]
		if len(bits_window) < self.precision:
			bits_window = bits_window + "0" * (self.precision - len(bits_window))
		val = int(bits_window, 2)

		offset = val - self.low
		pos = int(np.searchsorted(cum, offset, side="right") - 1)
		pos = max(0, min(pos, len(idx_top) - 1))
		token_id = int(idx_top[pos])

		base_low = self.low
		self.low = base_low + int(cum[pos])
		self.high = base_low + int(cum[pos + 1])
		emitted = self._shift_common_msbs()
		return token_id, emitted, step_kl

	def decode_step(self, prob_tensor, token_id):
		p_np = prob_tensor.detach().cpu().numpy().astype(np.float64)
		p_np = p_np / p_np.sum()
		_, idx_top, _, cum = self._subdivide(p_np)

		matches = np.flatnonzero(idx_top == token_id)
		if len(matches) == 0:
			raise ValueError(f"Token id {token_id} not in top-{self.top_h} Arithmetic Coding candidates")
		pos = int(matches[0])

		base_low = self.low
		self.low = base_low + int(cum[pos])
		self.high = base_low + int(cum[pos + 1])
		return self._shift_common_msbs()


class BinsCodec(BaseStegoCodec):
	"""Fixed-Bin Partition Steganography (Fang et al., ACL 2017)."""

	def __init__(self, b=3, vocab_size=None, excluded_ids=(), seed=42):
		assert b >= 1
		self.b = int(b)
		self.num_bins = 2 ** self.b
		self.seed = int(seed)
		self._vocab_size = None
		self._excluded = tuple(sorted(set(excluded_ids)))
		self._bins = None
		self._token_to_bin = None
		if vocab_size is not None:
			self._ensure_bins(vocab_size)

	def _ensure_bins(self, vocab_size):
		if self._vocab_size == vocab_size and self._bins is not None:
			return
		self._vocab_size = vocab_size
		excluded_set = set(self._excluded)
		valid_ids = np.array([i for i in range(vocab_size) if i not in excluded_set], dtype=np.int64)
		rng = np.random.RandomState(self.seed)
		rng.shuffle(valid_ids)
		self._bins = np.array_split(valid_ids, self.num_bins)
		self._token_to_bin = {}
		for g, arr in enumerate(self._bins):
			for tid in arr:
				self._token_to_bin[int(tid)] = g

	def encode_step(self, prob_tensor, bit_stream, bit_index, compute_kld1=False):
		p_np = prob_tensor.detach().cpu().numpy().astype(np.float64)
		p_np = p_np / p_np.sum()
		self._ensure_bins(len(p_np))

		step_kl = None
		if compute_kld1:
			q = np.zeros_like(p_np, dtype=np.float64)
			for arr in self._bins:
				best_tok = int(arr[np.argmax(p_np[arr])])
				q[best_tok] += 1.0 / self.num_bins
			step_kl = kl_divergence_bits(q, p_np)

		bits_slice = bit_stream[bit_index : bit_index + self.b]
		g = bits2int(bits_slice)
		bin_tokens = self._bins[g]
		best_tok = int(bin_tokens[np.argmax(p_np[bin_tokens])])
		return best_tok, bits_slice, step_kl

	def decode_step(self, prob_tensor, token_id):
		p_np = prob_tensor.detach().cpu().numpy().astype(np.float64)
		self._ensure_bins(len(p_np))
		if token_id not in self._token_to_bin:
			raise ValueError(f"Token id {token_id} not assigned to any bin")
		return int2bits_str(self._token_to_bin[token_id], self.b)


def build_codec(method, k=3, delta=1.5, top_h=200, bins_b=3, excluded_ids=()):
	method = method.lower()
	if method == "adg":
		return ADGCodec()
	if method in ("huffman", "hc"):
		return HuffmanCodec(k=k)
	if method in ("patient-huffman", "patient_huffman", "phc"):
		return PatientHuffmanCodec(k=k, delta=delta)
	if method in ("arithmetic", "ac"):
		return ArithmeticCodec(top_h=top_h)
	if method == "bins":
		return BinsCodec(b=bins_b, excluded_ids=excluded_ids)
	raise ValueError(f"Unknown steganography method: {method}")
