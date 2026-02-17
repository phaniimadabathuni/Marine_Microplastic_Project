**Marine Microplastic Project**

**Summary:** This repository contains code to analyze and model marine microplastic data. It includes data-processing and model-training scripts, a small example app, and the model artifacts (the large raw dataset `microplastic.mat` is excluded from the repository by design).

**Contents:**
- **`inspect_data.py`**: helper scripts to explore and visualize the dataset.
- **`train_model.py`**: training pipeline to build and save the model to `models/`.
- **`main.py`**: example entrypoint for running the trained model on new inputs.
- **`microplastic.mat`**: original raw data (excluded from git due to size). See "Data" below.
- **`models/`**: directory for saved model artifacts (a sample `microplastic_model.keras` is included).

**Requirements**
- Python 3.8+ (3.10 recommended)
- Install dependencies in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

**Quick start (run inference)**
1. Install dependencies (see above).
2. Ensure `models/microplastic_model.keras` exists (the repo contains a sample model). If you trained a new model, put it in `models/`.
3. Run the example inference:

```bash
python main.py
```

**Training the model**
1. Prepare the dataset: place `microplastic.mat` into the repo root or point your scripts to its path (this file is large and therefore excluded from git).
2. Run:

```bash
python train_model.py
```

This will create a trained model under `models/` (see `train_model.py` for hyperparameters and options).

**Inspecting the data**
- Use `inspect_data.py` to load and visualize samples from `microplastic.mat`.

```bash
python inspect_data.py
```

**Large data handling**
- `microplastic.mat` is ~381 MB and is excluded from git. Recommended options:
  - Use Git LFS: `git lfs install` then `git lfs track "microplastic.mat"` and re-add the file.
  - Or store the dataset externally (cloud storage, institutional server) and set `DATA_PATH` environment variable or update scripts to point to that path.

**Pushing large files to GitHub**
- If you want to keep `microplastic.mat` in the repo, use Git LFS. Example:

```bash
git lfs install
git lfs track "microplastic.mat"
git add .gitattributes
git add microplastic.mat
git commit -m "Add large dataset via Git LFS"
git push origin main
```

**Notes & tips**
- The repository has removed `microplastic.mat` from history to allow pushing to GitHub. If you need the file versioned, use Git LFS as shown above.
- Update `requirements.txt` if you add new dependencies during development.

**Contact / Credits**
- Project maintained by the repository owner. For questions, open an issue or contact the owner via the GitHub repository.

---

If you'd like, I can: add a sample `data/` loader, wire `DATA_PATH` env var into the scripts, or convert the repo to use Git LFS and re-add `microplastic.mat`.
