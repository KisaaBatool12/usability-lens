# UsabilityLens

A Streamlit web app for the MS thesis *Mining Software Repositories and Knowledge Extraction for Automated
Identification of Usability Issues in Mobile Applications*. It classifies a mobile-app review into one of 13 usability
concerns (ISO/IEC 9126, ISO/IEC 25010:2023, FURPS+) or *No Concern*, explains the prediction, and recommends what the
app team should do.

| Page | What it does |
|---|---|
| Overview | Thesis title, research pipeline, headline results and links to every page |
| Category insights | Which concerns each app category and platform raises most (expert labels) |
| Analyse a review | Label, confidence, runner-up label, word-level explanation, recommended actions, similar expert-labelled reviews, optional comparison of all models |
| App report | Upload a CSV/Excel of reviews (or pick an app from the dataset): label distribution, tone, per-app heatmap, prioritised action plan, CSV and Markdown downloads |
| Model performance | Leaderboard of every thesis experiment, deployed-model check, per-label results, confusion matrix, standard vs efficient attention |
| Usability framework | Label definitions, standards and cues, dataset explorer by app category |
| About | Method and limitations |

The models run with ONNX Runtime on the CPU (no PyTorch, no GPU), so the app fits the free Streamlit Community Cloud.

## 1. Prepare the models (once, in Colab)

Run `Export_Models_For_Web_App.ipynb` in Colab. It converts your saved models to compressed ONNX files, re-tests them
on the test set and uploads everything to a **private Hugging Face repository** named `usability-review-models`. At
the end it prints the two secrets you need in step 3. It also saves `Thesis/web_app_bundle.zip` on your Drive.

You need a free Hugging Face account and a **write** token saved as the Colab secret `HF_TOKEN`.

## 2. Put this folder on GitHub

1. Create a free GitHub account and a new repository (public or private), e.g. `usability-lens`.
2. Upload **all files and folders in this folder** (including the hidden `.streamlit` folder) to the repository:
   *Add file → Upload files*, drag the contents in, *Commit changes*. Do **not** upload a `bundle` folder.

## 3. Deploy on Streamlit Community Cloud (free)

1. Go to <https://share.streamlit.io>, sign in with GitHub and click **Create app → Deploy a public app from GitHub**.
2. Choose your repository, branch `main`, main file `streamlit_app.py`.
3. Open **Advanced settings**: choose Python 3.12 and paste into **Secrets**:
   ```toml
   BUNDLE_REPO = "your-hf-username/usability-review-models"
   HF_TOKEN = "hf_..."      # a Hugging Face token with READ access
   ```
4. Click **Deploy**. The first start takes 3–5 minutes (it installs packages and downloads the models).

**Optional: your name on the cover page and footer.** Add to Secrets:
```toml
THESIS_AUTHOR = "Your Name"
THESIS_SUPERVISOR = "Dr. Supervisor Name"
```

**If the app runs out of memory** (the free tier allows roughly 1–2.7 GB), add this secret to load only the smaller
models, then reboot the app from its menu:
```toml
APP_MODELS = "roberta-base,distilbert"
```

Free apps go to sleep after some days without visitors; anyone opening the link can wake them up in about a minute.

## Run on your own computer

```bash
pip install -r requirements.txt
# unzip Thesis/web_app_bundle.zip from Drive into a folder named "bundle" next to streamlit_app.py
streamlit run streamlit_app.py
```

## Files

```
streamlit_app.py          entry point: page setup, navigation, model picker
app_core/engine.py        model bundle download, ONNX inference, explanation, tone, similar reviews, TF-IDF model
app_core/knowledge.py     label definitions and the recommendation knowledge base
app_core/ui.py            styles, cards, badges and chart helpers
app_pages/*.py            the five pages
assets/style.css          visual design
.streamlit/config.toml    theme
sample_reviews.csv        small file for trying the App report page
```

## Notes for the thesis

- The deployed models are int8-compressed copies of the trained models (a small model that loses accuracy when compressed is deployed uncompressed). The export notebook re-scores each on the full
  test set and refuses to export a model whose macro-F1 drops by more than one point; the app shows both scores.
- The recommended actions are curated design guidance attached to each label (ISO 9241-110, Nielsen's heuristics),
  not model output. Tone (complaint or praise) uses the VADER word list.
- Explanations use occlusion: each word is removed in turn and the drop in the predicted label's probability is shown.
