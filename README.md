# Aspect-Based Sentiment Analysis

Predicts positive, negative, or neutral sentiment for a given review and product aspect. The original source implements a rule-based baseline, Standard BERT, Extended BERT with aspect markers, and RoBERTa.

| File or directory | Purpose |
| --- | --- |
| `src/data/` | Review-ID-grouped splits, model-specific tokenization, and SemEval conversion. |
| `src/models/` | Rules, aspect taxonomy, and three transformer classifiers. |
| `train_bert.py`, `train_extended.py`, `train_roberta.py` | Single-run training scripts. |
| `train_full_benchmark.py`, `experiments/` | Multi-seed and supplementary experiments. |
| `evaluate_all.py`, `evaluate_cross_domain.py` | In-domain and cross-domain metrics and error analysis. |
| `cli.py`, `demo.py` | Batch prediction and interactive demo. |
| `tests/` | Unit tests for dataset, splitting, metrics, and evaluation behavior. |

From this directory, use a Python environment compatible with `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python src/data/split.py
python train_roberta.py
python evaluate_all.py
```

To split and train, supply `data/reviews_all.csv` with the columns `id`, `review`, `aspect`, and `sentiment`. Use `positive`, `negative`, or `neutral` labels, and reuse the same `id` for each aspect of a review. The model tokenizers and encoders download on first use. The cross-domain loader can download or convert SemEval XML. For example, run `python src/data/semeval_loader.py --dataset laptop --output data/semeval_laptop.csv`. Datasets, saved checkpoints, and generated results are not part of this package.
