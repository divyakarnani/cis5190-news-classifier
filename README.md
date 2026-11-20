# CIS 5190 Final Project: News Source Classification (Track B)

Classify a news article as **Fox News** or **NBC News** from the headline part of its URL.

**Group ID: `195876`**. Use this exact ID on every leaderboard submission and on Gradescope.

## Layout
This repo is the course's "Proj B Template" folder exactly as provided (plus this README):
- `tested baseline/`: baseline `model.py`, `preprocess.py`, `train_baseline.py`, and trained `model.pt`
- `model_template.py`, `preprocess_template.py`: submission templates
- `eval_project_b.py`: local evaluator that mimics the leaderboard backend
- `url_train.csv`: 4,800 starter links

## Run the local evaluator
```bash
python eval_project_b.py --model "tested baseline/model.py" --preprocess "tested baseline/preprocess.py" \
  --csv url_train.csv --weights "tested baseline/model.pt"
```

## Leaderboard contract (Hugging Face)
- Submit `model.py`, `preprocess.py`, and optionally `model.pt`
- Use the same 6-digit **Group ID** every time
- CPU only, 7-minute limit; libraries: numpy, pandas, torch 2.9.1, torchvision, scikit-learn, opencv-python
- Test links are headline-only (e.g. `/some-headline`)

## Key dates
- **Oct 31**: team formation on Gradescope and at least one leaderboard submission
- **Dec 8**: final model, report, video, code, and Hugging Face dataset link

## Models (branch `models/tfidf-distilbert`)
Accuracy from `eval_project_b.py` (test.csv = 702 held-out url_train links; the provided baseline weights were trained on all of url_train, so the "fair" baseline below is retrained without val/test rows):

| Model | test.csv | val.csv | val_scraped.csv |
|---|---|---|---|
| Baseline (fair, url_train only) | 74.6% | 74.1% | 60.4% |
| `tfidf_lr/`: hashed TF-IDF (word 1-2 + char 2-5 grams) + logistic regression | 82.1% | 80.6% | 87.2% |
| `distilbert/`: fine-tuned DistilBERT, torch-only re-implementation | 83.0% | 83.9% | 90.1% |

- `tfidf_lr/`: `train.py` trains in about 2 min on CPU; `model.pt` (17 MB) is included.
- `distilbert/`: `train.py` fine-tunes with `transformers` (GPU; `sagemaker/` has the job entry point), and `convert.py` turns the checkpoint into `model.pt` for the torch-only `model.py` (the backend has no `transformers`) and checks that predictions match. `model.pt` is 133 MB, over GitHub's limit, so it isn't committed: rebuild it with `convert.py` or ask Divya for the file. `history.json` holds per-quarter-epoch accuracy for the report charts.
