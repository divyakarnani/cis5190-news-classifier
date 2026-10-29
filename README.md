# CIS 5190 Final Project: News Source Classification (Track B)

Classify a news article as **Fox News** or **NBC News** from the headline part of its URL.

**Group ID: `195876`**. Use this exact ID on every leaderboard submission and on Gradescope.

## Layout
- `baseline/`: course-provided baseline (`model.py`, `preprocess.py`, `train_baseline.py`)
- `templates/`: course-provided submission templates
- `eval_project_b.py`: local evaluator that mimics the leaderboard backend
- `data/url_train.csv`: 4,800 starter links

Baseline weights (`model.pt`, ~25MB) are not in git. Get them from the course
"Proj B Template" Drive folder (`tested baseline/model.pt`) and put them in `baseline/`.

## Run the local evaluator
```bash
python eval_project_b.py --model baseline/model.py --preprocess baseline/preprocess.py \
  --csv data/url_train.csv --weights baseline/model.pt
```

## Leaderboard contract (Hugging Face)
- Submit `model.py`, `preprocess.py`, and optionally `model.pt`
- Use the same 6-digit **Group ID** every time
- CPU only, 7-minute limit; libraries: numpy, pandas, torch 2.9.1, torchvision, scikit-learn, opencv-python
- Test links are headline-only (e.g. `/some-headline`)

## Key dates
- **Oct 31**: team formation on Gradescope and at least one leaderboard submission
- **Dec 8**: final model, report, video, code, and Hugging Face dataset link
