# ADG Steganography
This repository is our implementation of ADG.

**Provably Secure Generative Linguistic Steganography** (ACL 2021 *findings*)  
*Siyu Zhang, Zhongliang Yang, Jinshuai Yang, Yongfeng Huang*  
[https://arxiv.org/abs/2106.02011](https://arxiv.org/abs/2106.02011)


## Requirements
- PyTorch
- Numpy (`<2.0`)
- Scipy
- Gensim
- Cython, NLTK, PyArrow (`<19`)

In cloud environments supporting `.agents/environment.json`, dependencies are installed automatically.


## Datasets
### Option A: Automatic Cloud Download & Preprocessing (Recommended)
Directly fetch the three public corpora (**IMDb Movie**, **AG News**, **Sentiment140 Tweet**) from Hugging Face and preprocess them according to Section 5.1 of the paper:
```bash
# Default prepares 10,000 sentences per corpus for fast CPU reproduction; pass --max-sentences 0 for full corpus on GPU
python prepare_datasets.py --max-sentences 10000
```

### Option B: Manual Download
1. Download training data from the supplementary Baidu Netdisk link in [Issue #3](https://github.com/Mhzzzzz/ADG-steganography/issues/3):
   [百度网盘](https://pan.baidu.com/s/1vmqP02tULsh5o8RBKCHscQ?pwd=2025) (提取码：`2025`)
   *(Note: the original [Google Drive](https://drive.google.com/drive/folders/1cLNaXsr1Wmim4NDQJMWqUQCZpigca3jO?usp=sharing) and [百度网盘](https://pan.baidu.com/s/13EsaOcUIgD8YypjgY92Ikw) links have expired).*
2. Place `movie2020.txt`, `news2020.txt`, and `tweet2020.txt` inside the `data/` folder.


## Training Language Models
You can train from scratch (supports `--dataset movie|news|tweet`, `--epochs`, `--batch-size`, `--word-drop`):

### Training from scratch
```bash
python run_lm.py --dataset movie
python run_lm.py --dataset news
python run_lm.py --dataset tweet
```
The checkpoint files will be saved into `models/` folder (including `models/<dataset>-best.pkl`).

### Download Checkpoints
1. Original checkpoint links ([Google Drive](https://drive.google.com/drive/folders/1PaMf7vT9sWl-EByUGZOuXfDilN4zcM7w?usp=sharing) / [百度网盘](https://pan.baidu.com/s/1mIWB5XGTA-qKgTIm3zLtdQ), 提取码：`7xcr`).
2. Place the checkpoint files inside the `models/` folder.


## Generating Stegotext & Verifying Lossless Extraction
```bash
python adg-stega.py --dataset movie
python adg-stega.py --dataset news
python adg-stega.py --dataset tweet

# Verify 100% lossless secret bit recovery (Section 4.3)
python adg-extract.py --dataset all
```
The generated stegotext and embedded bitstreams will be saved into `stego/<dataset>/adg.txt` and `stego/<dataset>/adg.bit`.


## Quantitative Study
### Embedding Rate
```bash
cd measure/er
python measure_er.py
```
Results will be saved into `measure/er/er.json`.

### KL Divergence 1
```bash
cd measure/kld1
python measure_kld1.py --dataset all
```
Results will be saved into `measure/kld1/kld1.json`.

### KL Divergence 2
```bash
cd measure/kld2
python dataset_remove_unk.py
python build_vec.py
python measure_kld2.py
```
Results will be saved into `measure/kld2/kld2.json`.


## Citation
If you find our repository useful, please consider citing our paper:
```
```

## Acknowledgements
KLD2 is largely based on [sentence2vec](https://github.com/klb3713/sentence2vec).
