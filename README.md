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
