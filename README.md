# Model Evaluation Console (demo)

A lightweight API for comparing object detection predictions to labeled ground truth. This is a newly built demo, not a claim of prior professional work.

## Run
Requires Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs. Coordinates are normalized `[x1,y1,x2,y2]` boxes; predictions include a confidence score. The evaluator matches each prediction to the best unmatched ground-truth box of the same class at the chosen IoU threshold.
