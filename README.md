# Bee-A-Hero

Counting pollinator visits to pomegranate flowers from orchard video.

The system finds the flowers in a clip, detects and tracks the insects that come to them, and records how long each insect stays on each flower. A stay of two seconds or more counts as a feeding visit. Those visits go into a per-flower record, then a fruit-set and yield estimate, and finally a short plain-language report. There is a web app (upload a clip, get an annotated video and stats back), a live camera viewer for a phone or webcam, and the training pipeline behind both.

Stack: YOLO26, BoT-SORT, FastAPI, React, Gemini or Hugging Face for the assistant. Runs on CPU. Field work in Baku, Azerbaijan, on *Punica granatum*.

| | |
|---|---|
| Flower detection | YOLO26-m, mAP@0.5 0.808 |
| Insect detection | YOLO26-m, 5 classes, mAP@0.5 0.669 |
| What is counted | feeding visits (insect on a flower for at least 2 s), not frames; an insect hidden behind a petal is not counted twice |
| Biology | pollinators raise fruit set rather than being required for it: self-set 45%, cross-set 68%, so at most +23 points |
| App | web upload and dashboard (ports 8000 and 5173), live DroidCam viewer (port 8001), assistant |

## Quick start

Web app, back end and front end together:

```bash
bash bee-a-hero-app/start.sh      # http://localhost:5173  (login: demo@bee.dev / beehero123)
```

Live camera viewer, a separate service:

```bash
bash droidcam-live/start.sh       # http://localhost:8001
```

Real detection needs `torch`, `ultralytics` and `opencv` in the back-end venv. Install them once with `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r bee-a-hero-app/backend/requirements-cv.txt`. Without them, uploads return mock numbers.

## How it fits together

```
Camera video
   │
   ▼
[ DATA ]  clean, balanced, labelled training sets            notebooks/00_data_ready, 01_eda
   │                                                          src/data_pipeline/
   ▼
[ CV ]    flower + insect detection, BoT-SORT tracking        notebooks/02_cv
          landing episodes → per-flower / per-species CSVs     src/cv_engine/         done
   │
   ▼
[ ML ]    visits → effective dose → fruit-set dose–response    notebooks/03_ml
          → yield, with uncertainty                            src/ml_models/         scaffolding
   │
   ▼
[ LLM ]   pollination report for farmers                       notebooks/04_llm
                                                               src/llm_reporting/     scaffolding
```

Each stage has its own branch and merges into `main`:

| Stage | Branch | Notebooks | Package | Status |
|---|---|---|---|---|
| Data | `data` | `00_data_ready`, `01_eda` | `src/data_pipeline/` | built |
| CV | `cv` | `02_cv` | `src/cv_engine/` | trained, weights in the repo |
| ML | `ml` | `03_ml` | `src/ml_models/` | designed, scaffolding |
| LLM | `llm` | `04_llm` | `src/llm_reporting/` | designed, scaffolding |

`main` holds the shared layout. Every team fills in its own notebook and package; the slots that belong to other stages stay as empty placeholders, so all branches have the same structure and merge cleanly.

## 1. Data

The raw iNaturalist archive, plus a few bee and flower detection sets, becomes one labelled training set: 2,526 Insecta classes, 151,545 images, split 70 / 15 / 15, with no corrupt images and no image shared between splits.

Code is in `src/data_pipeline/` (`inaturalist_prep.py`, `eda.py`, `label_tools.py`, `flower/`) and notebooks `00_data_ready` and `01_eda`. `full_notebooks/` has standalone copies. The datasets used for retraining are listed in `data/raw/DATASETS_TO_DOWNLOAD.md` and in section 6.

## 2. Detection, tracking and visit counting

For each video the CV stage works out three things.

- Where the flowers are. A one-class YOLO26 detector finds each flower and gives it a fixed ID (`flower_1`, `flower_2`, ...).
- What visits them. A five-class YOLO26 detector (`bee, fly, beetle, bug, butterfly`) with BoT-SORT tracking gives every insect an ID and a type, decided by majority vote over its track. A small honeybee classifier then splits `bee` into honeybee (*Apis*) and other bees, since honeybees do most of the pollinating.
- How much. A landing episode is one unbroken stretch of an insect on a flower. Episodes of 2 s or longer are real landings; an insect flying past is not a visit. Each landing stores enter and exit time, dwell, type, `is_honeybee` and a per-species `pollination_weight`.

The insect type comes straight from the detector instead of a separate classifier on crops. Box and type are decided together on the full-resolution image, and that fixed the bee/fly mix-ups of an earlier version. We also tried instance segmentation with SAM-bootstrapped masks. On hard scenes it masked the flower instead of the insect, so we went back to boxes, which hold up better for counting.

### 2.1 Results

Trained locally on an RTX 3050 (6 GB). The second round of detectors (v2) beat the first (v1) on every metric. v3 is not a new model: it is the test-video CSVs and annotated videos produced again with the v2 detectors and the honeybee classifier. Only the v2 weights are in the repo.

| Detector | Version | mAP@0.5 | mAP@0.5:0.95 | Recall | Change |
|---|---|---|---|---|---|
| Flower (YOLO26m, 1 class) | v1 | 0.776 | 0.506 | 0.683 | imgsz 640 |
| Flower | v2 | 0.808 | 0.537 | 0.738 | imgsz 768, longer schedule |
| Insect (YOLO26m, 5 classes) | v1 | 0.618 | 0.404 | 0.581 | imgsz 640 |
| Insect | v2 | 0.669 | 0.476 | 0.623 | imgsz 768, mixup and copy-paste |

These are validation metrics of the best checkpoint (picked by mAP@0.5:0.95), the same `best.pt` that ships and that `notebooks/02_cv.ipynb` prints. From v1 to v2 the image size went from 640 to 768, mixup and copy-paste were added, and training ran longer. Small, camouflaged flies, beetles and bugs were the weak spot in v1. Insect recall rose from 0.581 to 0.623, and mAP@0.5:0.95 rose by 0.03 for flowers and 0.07 for insects, so the boxes in the annotated videos are visibly tighter.

The honeybee classifier is still rough. iNaturalist has only 168 training images of *Apis*, and the classifier reaches F1 0.523 (recall about 0.75, precision about 0.38, so it calls too many bees honeybees). Treat `is_honeybee` and the honeybee part of `pollination_score` as approximate until there is more *Apis* data.

Over the 20 test videos (476 s in total, 24 to 60 fps, 1280×720 up to 2732×1440), 19 clips had at least one real visit. The pipeline found 155 landing episodes, of which 31 were real landings: 21 honeybee, 4 other bee, 3 butterfly, 2 fly, 1 bug. It tracked 60 flowers with a total `pollination_score` of 1756.3, and 2 landings were inferred on flowers the detector missed. These counts come after a tracking clean-up with no retraining: type votes accumulate over the whole track, boxes are smoothed, and `MAX_INSECT_FRAME_FRAC` drops boxes that are too large to be an insect. The combined tables in `test_video_result/csv/` (`ALL_landings.csv`, `ALL_flower_summary.csv`) are the input to the ML and LLM stages.

### 2.2 Run it

The best weights are committed, so you can run it without training or downloading datasets. `--video` takes a folder or a single clip:

```bash
python -m src.cv_engine.video_detect \
    --video data/raw/Test_Video \
    --flower-weights   data/interim/cv_runs/flower_det2_v2_yolo26m/weights/best.pt \
    --insect-weights   data/interim/cv_runs/insect_multidet_v2_yolo26m/weights/best.pt \
    --honeybee-weights data/interim/cv_runs/honeybee_clf/best.pt \
    --save-video
```

In the notebook, open `notebooks/02_cv.ipynb` and run only the last cell (section 5, one-shot test). It loads the weights, prints both detectors' mAP, runs a test video and writes the CSVs. `full_notebooks/02_cv_full.ipynb` does the same without `import src`, for a fresh machine.

Output for each video, under `test_video_result/`:

- `csv/<video>_landings.csv`: one row per landing episode (enter, exit, dwell, type, `is_honeybee`, `is_real_landing` for 2 s or more, `flower_detected` as detected or inferred, `pollination_weight`)
- `csv/<video>_flower_summary.csv`: counts, dwell and `pollination_score` per flower
- `videos/<video>_annotated.mp4`: the video with flower and insect boxes, IDs, types and running counts

All videos are also combined into `csv/ALL_landings.csv` and `csv/ALL_flower_summary.csv`. Useful options: `--conf 0.2` (insect sensitivity), `--flower-conf 0.15`, `--target-fps 24`.

### 2.3 Cameras or test videos

`src.cv_engine.run_pipeline` chooses its input with one rule in `src/cv_engine/source.py`, which the web viewer uses too:

- Camera mode: if `data/camera/sources.txt` lists at least one camera that responds (device index, RTSP or HTTP URL, or a file path), each one is streamed live. Every time an insect lands on a flower and leaves, a row goes into `test_video_result/csv/live_landings.csv` and `daily_flower_counts.csv` is updated.
- Video mode: with no camera available it runs the batch in `data/raw/Test_Video/` and writes the `ALL_*.csv` files.

```bash
cp data/camera/sources.txt.example data/camera/sources.txt   # then list your cameras (or a test clip)
python -m src.cv_engine.run_pipeline                          # camera if one is active, else videos
```

A small web page shows the current source and the live and daily counts, refreshing on its own:

```bash
pip install -r src/webapp/requirements-web.txt
python -m src.webapp.app          # http://127.0.0.1:5000
```

## 3. From visits to fruit set and yield (in progress)

The CV tables go in, fruit set and yield come out. The model is designed, and the scaffolding is in `src/ml_models/`.

- Effective dose instead of a raw count. Species, dwell time, tracking reliability and weather all change what a visit is worth, so each flower's dose is `D = Σ w_species · φ(dwell) · reliability · weather_gate`. Imperfect tracking pushes the estimated value of pollinators down, and the weighting corrects for that.
- Weather. Visit rate is modelled as `λ = λ_max · f_T · f_W · f_VPD · f_H` with factors for temperature, wind, humidity (through vapour-pressure deficit) and hour of day, so a cold windy hour can be compared with a warm calm one. Weather affects both visits and fruit set, so it is treated as a confounder.
- Fruit set levels off as visits increase. It follows a Hill curve, `FruitSet(D) = P_self + (P_max − P_self) · D^n/(k^n + D^n)`, fitted as a binomial GLMM with random effects for plant, orchard and date, plus a term for flower type (bisexual or functionally male). The sample is small and there is no pomegranate baseline, so the fit is Bayesian with priors taken from other crops, and every yield number carries an interval.

The derivation, the pomegranate biology and the build order for `src/ml_models/` are in the ML team's reference document (`Bee_a_Hero_Unified_ML_Research`). There is no fitted pomegranate curve yet. What is missing is field data (fruit-set labels, flower-type labels, the same flower followed over time), not code. For now the deliverable is the modelling code, tested on simulated data.

## 4. Reports (in progress)

`src/llm_reporting/` turns the model output into a plain-language report with strict rules: use only fields that are present in the input, never calculate or invent a number, leave out topics with no data, and never guess at causes (weather, pests, how good a species is) unless that exact field exists. Model estimates are always labelled as estimates. The model uses weather as a feature; the report may only repeat weather the pipeline measured. The prompt and schema are designed; the code is scaffolding.

## 5. The app

The pipeline sits behind `bee-a-hero-app/` and `droidcam-live/`.

Web app: FastAPI back end on port 8000 (SQLite, JWT login) and a React/Vite front end on port 5173.

- Upload a clip and it runs through the same `count_visits_det` code as the offline CSVs. The annotated H.264 video and a cover frame are made during processing, so they play as soon as the job finishes. The page shows per-flower stats and a pollination breakdown.
- Assistant: choose Gemini or Hugging Face for each chat, or Auto, or the offline mock. Answers are based on the real CV and ML results and the user's own stats, with temperature 0.3 and top-p 0.9. API keys go in `backend/.env`, which git ignores.

Live camera (`droidcam-live/`, port 8001) is an MJPEG viewer.

- Connect a phone through DroidCam (paste `http://PHONE_IP:4747/video`) or use the laptop webcam, and switch between them in the browser without a restart. The phone and the PC must be on the same Wi-Fi network.
- It runs the trained flower and insect detectors with BoT-SORT, ignores people, and uses the same false-positive filters as the offline pipeline.
- Each landing is appended to `droidcam-live/live_out/live_landings.csv` (and a `.json`), in the same format the offline pipeline writes. A bee that disappears behind a petal is linked back to its track, so it counts once.

## 6. Repository layout

```
notebooks/                       # same slots on every branch; section 5 of 02_cv is the one-shot test
├── 00_data_ready.ipynb          # data prep
├── 01_eda.ipynb                 # exploratory analysis
├── 02_cv.ipynb                  # detection, tracking, landings (import src)
├── 03_ml.ipynb                  # ML slot
└── 04_llm.ipynb                 # LLM slot
full_notebooks/                  # standalone copies (no import src)
├── 00_data_ready_full.ipynb
├── 01_eda_full.ipynb
└── 02_cv_full.ipynb
src/
├── data_pipeline/               # iNaturalist prep, EDA, label tools, flower dataset builders
├── cv_engine/
│   ├── prepare_detect.py        # builds the YOLO detection sets (flower and 5-class insect)
│   ├── train.py                 # YOLO26 fine-tuning
│   ├── video_detect.py          # boxes, IDs and types (BoT-SORT), landing episodes, CSVs
│   ├── honeybee_clf.py          # honeybee vs other bee, run on bee crops
│   └── visit_counter.py         # FlowerTracker and shared helpers
├── ml_models/                   # ML slot (scaffolding)
└── llm_reporting/               # LLM slot (scaffolding)
data/interim/cv_runs/{flower_det2,insect_multidet}_v2_yolo26m/weights/best.pt   # committed
data/interim/cv_runs/honeybee_clf/best.pt                                       # committed
test_video_result/csv/ALL_landings.csv, ALL_flower_summary.csv                  # committed
test_video_result/videos/<video>_annotated.mp4                                  # local only
```

## 7. Retraining the detectors

You only need this to train new weights. Download the datasets below into `data/raw/` (git ignores it), then run `prepare_detect` and `train`. Details are in `data/raw/DATASETS_TO_DOWNLOAD.md`.

| Dataset | Used for | Source |
|---|---|---|
| Bee Detection in the Wild (Kaggle) | bees in video frames | kaggle.com/datasets/birdy654/bee-detection-in-the-wild |
| Roboflow bee COCO sets | bees | Roboflow Universe |
| Roboflow flower COCO sets | flowers | Roboflow Universe |
| Flower-visits (Zenodo, Ștefan 2025) | insect types and flower regions | nature.com/articles/s41598-025-16140-z |
| iNaturalist 2021 | extra images for rare classes | github.com/visipedia/inat_comp/tree/master/2021 |

```bash
python -m src.cv_engine.prepare_detect both          # flower and insect datasets (+ iNat images)
python -m src.cv_engine.train --data data/interim/flower_det2/data.yaml \
    --name flower_det2_v2_yolo26m --model yolo26m.pt --epochs 100 --imgsz 768 --batch 8
python -m src.cv_engine.train --data data/interim/insect_multidet/data.yaml \
    --name insect_multidet_v2_yolo26m --model yolo26m.pt --epochs 70 --imgsz 768 --batch 4 \
    --mixup 0.1 --copy-paste 0.1
python -m src.cv_engine.honeybee_clf --model efficientnet_b0 --epochs 30 --batch 16
```

## 8. Reproducibility

The seed is fixed (`SEED = 42` in `src/config.py`) and paths are relative to the repo root, so there is nothing to set per machine. Training uses the `fork` start method (needed on Python 3.14) and also runs on Windows.

## Team

| Member | Role |
|--------|------|
| Asif Habilov | Team lead: planning, research direction, ML and CV engineering, testing |
| Raul Ibrahimov | Data research and ML engineering: dataset curation, model training |
| Narmin Dirayeva | LLM and ML engineering: reporting, model development |
| Khaver | Data and LLM: collection, annotation, quality checks |
