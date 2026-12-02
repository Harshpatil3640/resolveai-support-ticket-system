# ResolveAI – AI-Powered Support Ticket Management System

ResolveAI is an AI-powered customer support ticket management system built using Python, FastAPI, SQLAlchemy, SQLite and Machine Learning.

The system serves three roles. **Customers** submit and follow their own support requests. **Agents** claim tickets from a shared queue and work on the tickets assigned to them. **Administrators** assign and reassign work, manage user accounts and oversee the whole queue. A machine-learning classifier predicts the most likely ticket category when a ticket is created, while people retain control over the final classification.

## Key Features

### Ticket Management
- Create support tickets (every role); customers see only their own.
- Retrieve individual tickets.
- List tickets with filtering, pagination and an exact total (`X-Total-Count`).
- Search tickets by title and description.
- Update ticket information (administrators, or the assigned agent).
- Delete tickets (administrators).

### Ticket Assignment and Agent Workflow
- Administrators assign, reassign and unassign tickets to active agents.
- Agents claim unassigned Open or In Progress tickets from the queue.
- Status transitions follow fixed rules (for example, a Resolved ticket can
  be reopened as In Progress but never set back to Open).
- Persistent ticket history: creation, assignment, reassignment,
  unassignment and status changes, with the acting user and time.
- Optimistic concurrency: every change checks the ticket's version, so
  simultaneous edits never silently overwrite each other (`409`).
- Deactivating an agent, or removing their agent role, automatically
  unassigns their unresolved tickets in the same transaction.
- Customer privacy: customers see whether a request is being handled, never
  which agent is handling it.

See [Ticket Assignment and Agent Workflow](#ticket-assignment-and-agent-workflow).

### Authentication and Security
- JWT-based authentication.
- Password hashing.
- Protected API endpoints.
- Token revocation during logout.
- Login rate limiting per client IP + account, per client IP and per
  account (`429` with `Retry-After`), with equal-cost responses for unknown
  accounts, wrong passwords and inactive accounts.
- Bounded Argon2 concurrency and authentication audit events.
- Role-based access control with three roles: `admin`, `agent` and `customer`,
  enforced by the API on every request.

### User Administration
- Admin-only API to list, search, filter, retrieve and create user accounts.
- Role changes and account activation/deactivation, effective immediately.
- Safeguards against self-demotion, self-deactivation and removing the last active administrator.
- Administrative and ticket workflow actions recorded in a dedicated audit log (`resolveai.audit`).

### Web Frontend
- Role-specific dashboards: global statistics and the unassigned count for
  administrators, a personal workload view for agents, and a self-service
  view for customers.
- Ticket list with search, filters, an assignment filter and pagination.
- Ticket details with editing, assignment (administrators), claiming
  (agents) and an activity timeline (staff).
- Operations analytics and model evaluation for staff.

### AI Ticket Classification
- Category suggestion during ticket creation, from the ticket title and
  description (character-level TF-IDF + Logistic Regression).
- Suggestions are advisory and staff-only; customers never receive AI data.
- Confidence threshold with abstention ("No confident AI suggestion —
  manual classification required").
- Model artifact verified against a committed SHA-256 manifest before it is
  loaded; the model version is stored with every prediction.
- Graceful fallback: tickets are created normally when the model is
  unavailable.
- Human agents can correct the final ticket category without overwriting the original AI prediction.
- "Why this suggestion?" (staff only): an exact, model-derived explanation
  of each prediction — the terms in the ticket that moved the model toward
  its top category or toward the runner-up, and the model's baseline.
- The suggestion threshold in force when a prediction is made is stored
  with it, so later changes to the setting never change whether it was a
  suggestion. Older predictions, made before this was recorded, are
  treated as historical.
- Explicit staff review of AI suggestions (administrators, or the agent
  the ticket is assigned to): **Accept** or **Correct**, recorded in an
  append-only review history with the model version, the thresholds and a
  check of whether the current model still reproduces the prediction.
- AI feedback monitoring on the analytics page: how staff responded to
  confident suggestions on real tickets. These are agent-agreement
  figures, **not** model accuracy.

### Machine Learning
- Dataset inspection and quality analysis.
- Duplicate instruction analysis.
- Group-aware training, validation and test splitting.
- Comparison of word-level, character-level and hybrid TF-IDF models.
- Classification reports and confusion matrices.
- Final model evaluation on an untouched test set.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Backend Framework | FastAPI |
| Database | SQLite |
| ORM | SQLAlchemy |
| Schema Migrations | Alembic |
| Frontend | HTML, CSS, vanilla JavaScript, Bootstrap 5.3.8 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Text Vectorisation | TF-IDF |
| Classification | Logistic Regression |
| Model Persistence | Joblib |
| Authentication | JWT |
| Testing | Pytest |
| API Documentation | Swagger UI / OpenAPI |
| Version Control | Git and GitHub |

## Project Architecture

The project follows a modular monolithic architecture.

```text
resolveai-support-ticket-system/
│
├── app/
│   ├── main.py                    # FastAPI app, routers, static frontend
│   ├── api/
│   │   ├── dependencies.py        # current user and role requirements
│   │   └── routes/
│   │       ├── admin.py           # user management (admin only)
│   │       ├── analytics.py       # statistics and model performance (staff)
│   │       ├── auth.py            # login, logout, current user
│   │       └── tickets.py         # tickets, assignment, claim, status, history
│   │
│   ├── core/
│   │   ├── audit_logging.py       # resolveai.audit logger and record helpers
│   │   ├── config.py              # validated settings, loaded at start-up
│   │   ├── request_limits.py      # maximum request body size
│   │   ├── roles.py               # admin, agent, customer
│   │   ├── security.py            # password hashing and JWTs
│   │   └── settings.py            # environment variable parsing and validation
│   │
│   ├── db/
│   │   ├── database.py            # engine and sessions
│   │   ├── locking.py             # shared serialised transactions
│   │   ├── migrations.py          # migration and head-schema checks
│   │   ├── check_baseline.py      # verify/stamp pre-Alembic databases
│   │   ├── init_db.py
│   │   ├── errors.py
│   │   ├── safe_logging.py
│   │   ├── schema_inspection.py
│   │   └── base.py
│   │
│   ├── models/
│   │   ├── user.py
│   │   ├── ticket.py
│   │   ├── ticket_event.py        # ticket history
│   │   ├── ticket_ai_feedback.py  # staff reviews of AI suggestions
│   │   └── revoked_token.py
│   │
│   ├── schemas/                   # admin, analytics, auth, ticket
│   │
│   ├── services/
│   │   ├── auth_service.py
│   │   ├── ticket_service.py      # create, list, count, delete
│   │   ├── ticket_workflow.py     # assignment, claim, status, edits, history, AI reviews
│   │   ├── user_service.py        # user administration
│   │   ├── user_locking.py        # shared administrator row locks
│   │   ├── analytics_service.py
│   │   └── ai_feedback_metrics.py # AI feedback monitoring figures
│   │
│   ├── scripts/
│   │   ├── create_admin.py
│   │   ├── create_agent.py
│   │   ├── reset_agent_password.py
│   │   └── provisioning.py
│   │
│   └── ml/
│       ├── __init__.py
│       ├── predictor.py         # verified model loading, prediction, suggestions
│       └── explainer.py         # exact explanations of predictions (staff only)
│
├── alembic/
│   ├── env.py
│   └── versions/
│       ├── 0001_baseline_schema.py
│       ├── 0002_add_users_token_version.py
│       ├── 0003_ticket_assignment_and_events.py
│       ├── 0004_ticket_messages.py
│       ├── 0005_notifications.py
│       ├── 0006_ticket_prediction_model_version.py
│       └── 0007_ticket_ai_feedback.py
│
├── frontend/
│   ├── index.html                 # sign-in
│   ├── dashboard.html             # role-specific dashboards
│   ├── tickets.html               # ticket list and details
│   ├── analytics.html             # staff analytics
│   ├── css/                       # style, dashboard, tickets, analytics
│   └── js/
│       ├── common.js              # shared auth, requests, roles
│       ├── app.js                 # sign-in
│       ├── dashboard.js
│       ├── tickets.js
│       ├── ai_explanation.js      # "Why this suggestion?" panel (staff)
│       ├── ai_feedback.js         # accept/correct AI review panel (staff)
│       ├── ai_feedback_analytics.js # AI feedback monitoring section (staff)
│       └── analytics.js
│
├── ml/
│   ├── inspect_dataset.py
│   ├── analyse_dataset_quality.py
│   ├── inspect_text_variation.py
│   ├── inspect_unknown_flags.py
│   ├── prepare_dataset.py
│   ├── train_baseline.py
│   ├── analyse_validation_errors.py
│   ├── audit_intent_overlap.py
│   ├── train_char_baseline.py
│   ├── inspect_remaining_errors.py
│   ├── train_hybrid_baseline.py
│   ├── evaluate_final_model.py
│   ├── write_model_manifest.py      # authorise a regenerated artifact
│   └── analyse_confidence_threshold.py
│
├── data/
│   ├── raw/                 # Downloaded dataset (not committed)
│   └── processed/           # Prepared datasets (not committed)
│
├── models/
│   ├── ticket_category_classifier.joblib         # generated locally (not committed)
│   └── ticket_category_classifier.manifest.json  # committed: version, SHA-256, labels
│
├── reports/
│   ├── validation_metrics.json
│   ├── validation_confusion_matrix.csv
│   ├── char_validation_metrics.json
│   ├── char_validation_confusion_matrix.csv
│   ├── hybrid_validation_metrics.json
│   ├── hybrid_validation_confusion_matrix.csv
│   ├── final_test_metrics.json
│   ├── final_test_confusion_matrix.csv
│   └── confidence_threshold_analysis.json
│
├── tests/                       # pytest suite (in-memory/temporary databases)
│
├── docs/
│   ├── architecture.md
│   ├── database-migrations.md
│   └── requirements.md
│
├── .env.example
├── .gitignore
├── alembic.ini
├── requirements.txt
├── LICENSE
├── THIRD_PARTY_NOTICES.md
└── README.md
```

The trained model, raw dataset, processed datasets and individual error-analysis reports are generated or maintained locally and are not included in the repository.

## Machine Learning Pipeline

### Dataset

The project uses the Bitext Customer Support LLM Chatbot Training Dataset.

Dataset source:

https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset

The original dataset contains 26,872 records and includes:

- `flags`
- `instruction`
- `category`
- `intent`
- `response`

For the initial category-classification model:

- Input feature: `instruction`
- Target variable: `category`

The `flags`, `intent` and `response` columns are not used as model input features.

The downloaded CSV contains 11 observed category labels:

1. ACCOUNT
2. CANCEL
3. CONTACT
4. DELIVERY
5. FEEDBACK
6. INVOICE
7. ORDER
8. PAYMENT
9. REFUND
10. SHIPPING
11. SUBSCRIPTION

### Data Preparation

The preparation workflow includes:

1. Loading and inspecting the source dataset.
2. Removing duplicate instructions.
3. Normalising instructions for grouping.
4. Checking instruction groups for conflicting categories.
5. Performing stratified, group-aware splitting.
6. Verifying that normalised instruction groups do not overlap between splits.

After exact instruction deduplication:

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 15,766 | 64% |
| Validation | 3,942 | 16% |
| Testing | 4,927 | 20% |
| Total | 24,635 | 100% |

Normalised instruction groups are kept separate across the three splits.

**Dataset metadata note:** The upstream dataset card describes 27 intents across 10 categories. However, inspection of the downloaded v11 CSV identified 11 distinct category labels. This project preserves the actual labels found in the CSV without silently renaming or merging categories.

### Model Experiments

Three machine-learning approaches were evaluated.

**Experiment 1: Word-level TF-IDF + Logistic Regression**

Uses word unigrams and bigrams to represent ticket instructions.

**Experiment 2: Character-level TF-IDF + Logistic Regression**

Uses character n-grams with the `char_wb` analyzer and an n-gram range of 3–5.

**Experiment 3: Hybrid TF-IDF + Logistic Regression**

Combines word-level and character-level features using Scikit-learn's `FeatureUnion`.

### Validation Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Word-level TF-IDF | 99.6449% | 0.996573 |
| Character-level TF-IDF | 99.9493% | 0.999664 |
| Hybrid TF-IDF | 99.9239% | 0.999432 |

Character-level TF-IDF achieved the strongest validation performance and was selected for final evaluation.

### Final Test Results

The selected character-level model was retrained using the combined training and validation datasets and evaluated on the untouched test dataset.

| Metric | Result |
|---|---:|
| Test records | 4,927 |
| Accuracy | 99.9188% |
| Macro F1 | 0.999200 |
| Weighted F1 | 0.999188 |
| Incorrect predictions | 4 |

These results represent performance on the held-out portion of the selected Bitext dataset. They should not be interpreted as verified performance on real-world customer-support traffic.

### Final Model Configuration

**Feature extraction:**
- Analyzer: `char_wb`
- N-gram range: `(3, 5)`
- Minimum document frequency: `2`
- Maximum document frequency: `0.95`
- Sublinear term frequency: enabled

**Classifier:**
- Algorithm: Logistic Regression
- Maximum iterations: `1000`
- Random state: `42`

The final model is saved locally as:

```text
models/ticket_category_classifier.joblib
```

and authorised by the committed manifest
`models/ticket_category_classifier.manifest.json` (see
[Model integrity](#model-integrity)).

## AI Category Suggestions

The trained classifier suggests a category for each new ticket. Suggestions
are **advisory and staff-only**: staff decide the final category, and
customers never see any AI information.

### What the model is

| Item | Value |
|---|---|
| Model | Character TF-IDF (`char_wb`, 3–5-grams) + Logistic Regression (scikit-learn 1.9.1) |
| Version | `bitext-char-lr-2026.11.16` |
| Training data | Bitext customer-support dataset (synthetic, templated e-commerce messages) |
| Labels | `ACCOUNT`, `CANCEL` (cancellation fee), `CONTACT`, `DELIVERY`, `FEEDBACK`, `INVOICE`, `ORDER`, `PAYMENT`, `REFUND`, `SHIPPING` (shipping address), `SUBSCRIPTION` (newsletter) |
| Score | Highest class probability; **uncalibrated** |

The 11 labels are the model's vocabulary, not a restriction on human
classification: staff may enter any category (for example "Technical
issue") when none of the labels fits. The model has no "other" class, so it
always picks one of its labels; the confidence threshold below is what lets
it abstain.

### Ticket creation workflow

1. An authenticated user (customer, agent or administrator) submits a ticket.
2. The model receives the ticket **title and description**, NFKC-normalised
   with whitespace collapsed and cut to the first **2,000 characters**. Only
   this inference copy is shortened; the stored ticket keeps its full text
   (descriptions up to 10,000 characters, as before).
3. The raw top label, its score and the model version are stored in
   `predicted_category`, `prediction_confidence` and
   `prediction_model_version`. The final `category` is never set by the
   model.
4. The ticket and its `created` history event are saved together; the
   ticket starts Open and unassigned.
5. An administrator or the assigned agent confirms or corrects the final
   category.

If the model is unavailable or inference fails, the ticket is still created
and the three prediction fields stay empty. Nothing about the ticket text is
ever logged; the log records only the model version and whether the score
reached the threshold.

### Confidence threshold and abstention

`AI_CATEGORY_MIN_CONFIDENCE` (default **0.70**, any value from 0 to 1) is the
lowest score shown as a suggestion. When a prediction is stored, the value
in force is stored with it (`prediction_min_confidence`, migration `0007`).
Staff responses include an `ai_suggestion` object derived from the stored
score and that recorded threshold; only historical predictions, made before
the threshold was recorded, use the current setting:

| `status` | Meaning | `category` |
|---|---|---|
| `suggested` | Score ≥ threshold | the suggested label |
| `no_confident_suggestion` | A score exists but is below the threshold: "No confident AI suggestion — manual classification required." | `null` |
| `unavailable` | No prediction (model unavailable, or ticket predates the model) | `null` |

The raw `predicted_category` and `prediction_confidence` stay in staff
responses even below the threshold, so future evaluation can use them, but
the interface shows only `ai_suggestion`. Changing the setting affects new
predictions and the display of historical ones; a prediction with a
recorded threshold keeps its state.

**How 0.70 was chosen.** `python -m ml.analyse_confidence_threshold` writes
[`reports/confidence_threshold_analysis.json`](reports/confidence_threshold_analysis.json).
It selects on the Bitext validation split (scored by a model trained on the
training split only), confirms on the untouched test split with the
production model, and adds 30 hand-written out-of-scope probes (IT, HR and
facilities requests, nonsense) and 20 hand-written in-scope probes phrased
as tickets. The probes were written for this analysis, are not real
customer data and are far too few to measure accuracy. Rule: among
thresholds keeping at least 99% of Bitext validation predictions, take the
one that abstains on the most out-of-scope probes (lowest on a tie). The
rule was chosen after reviewing the curves.

| Threshold | Bitext validation: suggested / correct when suggested | Bitext test: suggested / correct | Out-of-scope probes abstained | In-scope probes: suggested / correct |
|---:|---|---|---:|---|
| 0.50 | 99.8% / 100% | 99.8% / 99.98% | 86.7% | 90% / 100% |
| 0.60 | 99.6% / 100% | 99.6% / 99.98% | 93.3% | 90% / 100% |
| **0.70** | **99.3% / 100%** | **99.3% / 100%** | **96.7%** | **70% / 100%** |
| 0.80 | 98.1% / 100% | 98.3% / 100% | 96.7% | 60% / 100% |
| 0.90 | 92.3% / 100% | 94.4% / 100% | 96.7% | 45% / 100% |

Abstaining costs little (staff classify manually, as they always may), so
the rule favours it. On the Bitext test split the expected calibration
error is 0.031 (Brier score 0.0046); that describes synthetic data only.
**No threshold guarantees a correct suggestion on real ResolveAI tickets**,
and a score is not a probability of being correct. The three tickets that
existed before this change scored 0.31–0.60, below the threshold: real
tickets look different from the training data.

### Model integrity

The model file is a joblib (pickle) file, and loading a pickle can run
code, so the application loads it only after verifying it
(`app/ml/predictor.py`):

- Fixed paths: `models/ticket_category_classifier.joblib` and the committed
  manifest `models/ticket_category_classifier.manifest.json`. No setting,
  request or upload can change them.
- The manifest records the model version, SHA-256, labels, training data,
  scikit-learn version, feature configuration, benchmark references and
  calibration status.
- The artifact is read into memory (at most 64 MiB) and its SHA-256 compared
  with the manifest **before** it is deserialised; only the verified bytes
  are loaded. The loaded object must have exactly the manifest's labels and
  must score a fixed probe sensibly.
- Any failure (`manifest_missing`, `manifest_invalid`, `artifact_missing`,
  `artifact_too_large`, `checksum_mismatch`, `load_failed`,
  `invalid_model`) makes suggestions unavailable. The application still
  starts and tickets are still created. One warning with the reason code is
  logged, never a path, checksum or stack trace.
- The model is loaded once, at start-up (in a worker thread) or on first
  use, under a lock, so concurrent first requests share a single instance.
  A failed load is not retried: restart the application after fixing it.

### Provisioning the model artifact

The model file is **not committed** (`models/*.joblib` is git-ignored, and
the dataset it is derived from is not redistributed); only its manifest is.
A fresh clone therefore has no model, and AI suggestions are unavailable
until you provision it:

1. Download the dataset ([4. Download the dataset](#4-download-the-dataset)).
2. `python -m ml.prepare_dataset`, then `python -m ml.evaluate_final_model`.
3. The regenerated file is not guaranteed to be byte-identical to the
   authorised one, so it will normally fail the checksum check. Authorise
   it deliberately with a **new** version, review the result, and commit the
   manifest through a pull request:

   ```cmd
   python -m ml.write_model_manifest --version bitext-char-lr-YYYY.MM.DD
   python -m ml.analyse_confidence_threshold
   ```

   Writing the manifest is what allows the application to unpickle that
   file, so only do it for a file you produced yourself from this pipeline.

Alternatively, copy the authorised artifact from a trusted location. It is
accepted only if its SHA-256 matches the committed manifest.

### Model status

`GET /api/analytics/model-status` (administrators and agents) reports
whether the model is loaded, its version and labels, the threshold, that the
score is uncalibrated, and a fixed reason code when it is unavailable. The
public `/api/health` endpoint is unchanged and says nothing about the model.

### Human-in-the-loop classification

| Field | Purpose | Visible to |
|---|---|---|
| `category` | Final category assigned or confirmed by staff | everyone |
| `predicted_category` | Raw top label from the model | staff |
| `prediction_confidence` | Raw, uncalibrated score of that label | staff |
| `prediction_model_version` | Manifest version of the model that predicted | staff |
| `prediction_min_confidence` | Suggestion threshold recorded with the prediction (`null`: no prediction, or historical) | staff |
| `ai_suggestion` | Suggestion state shown in the interface | staff |
| `ai_eligibility` | Whether the stored prediction was a suggestion: `suggested`, `below_threshold`, `historical` or `no_prediction` | staff |
| `ai_feedback` | The current (latest) staff review of the suggestion, or `null` | staff |

None of the prediction fields can be sent or edited by clients (`422`). An
agent can change the final category without modifying the original
prediction, either by editing the ticket or through an explicit review
([Reviewing a suggestion](#reviewing-a-suggestion-staff-only)).

### Explaining a prediction (staff only)

In the ticket details, staff can open **"Why this suggestion?"** under the
AI suggestion. It is loaded only when opened (at most once per ticket
version while the details stay open) from
`GET /api/tickets/{ticket_id}/ai-explanation` (administrators and agents;
customers `403`, signed-out `401`, unknown ticket `404`). It is calculated
on demand from the ticket's current text and the already-verified model;
nothing is stored, no migration is needed, and the ticket, its prediction
and its final category are never changed.

**What it shows.** The model scores every category with
`z = x · W + b` (TF-IDF features `x`, one coefficient row and one intercept
per category) and its score is the softmax of `z`. The explanation compares
the top category *k* with the **runner-up** *j* (the second-highest score)
and splits the difference exactly:

```text
margin = z_k − z_j = Σ_f x_f · (W[k,f] − W[j,f])  +  (b_k − b_j)
                   = feature evidence             +  model baseline
exp(margin) = score_k / score_j
```

- **Terms in this ticket.** The model reads character 3–5-grams inside
  whitespace-separated tokens, so every n-gram belongs to a token of the
  ticket. Each token's contribution is the sum of its n-grams'
  contributions (an n-gram shared by several tokens is split by occurrence
  count), so the terms add up exactly to the feature evidence. Terms are
  the lower-cased tokens as the model saw them, punctuation included
  (`order.`); they are not phrases or concepts, and raw n-grams are never
  shown. Up to five terms are listed on each side ("Supporting REFUND",
  "Favouring ORDER"), with totals and counts that cover every term.
- **Model baseline.** `b_k − b_j`: the part of the margin that comes from
  the model's intercepts, not from the text. When it is larger than the
  term evidence the panel says that most of the lead comes from the
  baseline. A ticket with no recognised n-gram is explained by the
  baseline alone ("No recognised model terms were found in this ticket.").
- **Low confidence.** A prediction below `AI_CATEGORY_MIN_CONFIDENCE` is
  explained too ("No confident AI suggestion. Top candidate: …"), with the
  score and the threshold.
- **Long tickets.** The model reads only the first 2,000 characters, so the
  explanation does too and says so; the last token can be cut.

**What it is not.** It describes how the model ranked two categories for
this text. It is not causal and not counterfactual: the features are
L2-normalised, so a term's contribution is not what would change if the
term were removed. The scores are uncalibrated and the explanation does
not say whether the prediction is correct. The model never knows that a
ticket is "out of scope"; the panel never claims it does.

**Stale predictions.** The stored prediction is recomputed from the
current text before anything is explained. If the stored model version is
missing (tickets from before Phase 13B) or differs, or the category or score
(beyond 1e-9) differs — for example after staff edited the title or
description — the response is `unavailable` with reason
`prediction_mismatch` and no contributions: a fresh explanation is never
presented as the reason for an older prediction.

| `status` / `reason` | Meaning |
|---|---|
| `available` | The stored prediction was reproduced and explained (also below the threshold) |
| `unavailable` / `no_prediction` | No prediction was stored for the ticket |
| `unavailable` / `model_unavailable` | The model is not loaded (missing, checksum mismatch, …) |
| `unavailable` / `prediction_mismatch` | The stored prediction is not what the current text and model give |
| `unavailable` / `invalid_input` | The stored text cannot be used as model input |
| `unavailable` / `unsupported_model` | The loaded model is not the structure the explainer supports |
| `unavailable` / `explanation_failed` | A reconciliation check or the calculation failed |

The explainer (`app/ml/explainer.py`) accepts only a `TfidfVectorizer`
(`char_wb`) followed by a multinomial `LogisticRegression` whose shapes,
labels and softmax behaviour it verifies, and every explanation is checked
against the model's own `decision_function` and `predict_proba` before it is
returned. A future model of a different kind is reported as
`unsupported_model` instead of being explained with the wrong formula.
Responses stay under 2 KB, terms are rendered as plain text only, and
neither ticket text nor terms are logged; no coefficient, vocabulary or
other model internal is ever returned.

### Reviewing a suggestion (staff only)

In the ticket details, staff who manage the ticket (an administrator, or
the agent it is assigned to) see **Accept AI category** and **Correct…**
under a confident suggestion. Other staff see the review status only;
customers see nothing. The server enforces every rule.

- **Accept** sets the final category to the suggested label. If a
  different final category is already set, the interface asks first.
- **Correct** sets it to a category the staff member enters: one of the 11
  labels (offered as suggestions) or any other text, 1–100 characters.
  A "correction" equal to the suggestion (ignoring case and surrounding
  spaces) is refused; accept it instead.
- Each decision adds a row to an **append-only** review history
  (`ticket_ai_feedback`); **Change review** adds another, and earlier rows
  are kept. The ticket's current review is its latest. Repeating the
  current decision changes nothing.
- A ticket without a prediction, or below its recorded threshold, cannot be
  reviewed. A historical prediction can be reviewed only while it is shown
  as a suggestion under the current setting, and is reported separately.
- Every review records the decision, the stored prediction (category,
  score, model version), the prediction-time and review-time thresholds and
  a **prediction check**: whether the current model, given the current
  ticket text, still reproduces the stored prediction
  (`matched_current_model`, `different_current_prediction`,
  `model_version_unknown`, `model_version_different`, `model_unavailable`
  or `check_failed`). A mismatch never proves the text was edited, and a
  prediction without a recorded model version is never recomputed.
- The panel notes "Current final category does not match the recorded AI
  review." when the final category was later set to something else; it
  compares two current values and implies no edit history.

The review never changes the original prediction. Requests carry the
ticket's `expected_version`; a stale request gets `409`. Each review is
audited without the corrected category text
([Audit Logging](#audit-logging)).

### AI feedback monitoring and its limits

The analytics page section **AI Feedback (agent reviews)**
(`GET /api/analytics/ai-feedback`) shows how staff responded to confident
suggestions on real tickets:

- **Current cohort** (threshold recorded at prediction time): eligible and
  below-threshold predictions, reviewed / not reviewed, accepted /
  corrected (to a model label or outside the labels), implicit matches
  (final category equals the prediction *without* a review; information
  only, never counted as accepted), and review, acceptance and correction
  rates.
- **Historical cohort** (threshold never recorded): the same review counts
  and acceptance and correction rates, but **no review rate**; it is never
  combined with the current cohort.
- Breakdowns by predicted category and model-score band (current cohort)
  and by model version (both cohorts; predictions without a version are
  "Unrecorded (before 13B)"), with a model-version filter.
- Every rate is shown with its numerator and denominator; its value only
  when **its own** denominator is at least 30, and correction rates with a
  Wilson 95% interval only then.

These figures describe **agent agreement, not model accuracy**: only
suggestions above the threshold are reviewed, staff choose which tickets to
review and see the suggestion before deciding, and final categories are
not limited to the model's labels. The page repeats this disclaimer.

The **Bitext benchmark** figures above, and in "AI Model Performance" on the
analytics page, are synthetic test-split results, not real-world ResolveAI
accuracy. Measuring real accuracy would need a separate evaluation: a
random sample of all predictions (including those below the threshold),
labelled by reviewers who do not see the suggestion, against a category
scheme that covers real tickets, with enough cases per category. Nothing
retrains the model automatically, and no retraining workflow exists yet.

## API Endpoints

All ticket endpoints require authentication.

### Authentication

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/auth/login` | Authenticate a user (rate limited; see [Login Rate Limiting](#login-rate-limiting-and-authentication-hardening)) |
| GET | `/api/auth/me` | Retrieve the authenticated user's profile (including role) |
| POST | `/api/auth/logout` | Revoke the current access token |

`POST /api/auth/login` takes an OAuth2 password-grant form
(`application/x-www-form-urlencoded`: `username` = email, at most 255
characters, and `password`, at most 128). It answers `200` with a token,
`401 {"detail": "Incorrect email or password."}` for every rejected sign-in
(unknown account, wrong password or deactivated account alike), `422` for a
missing or oversized field, and `429` with `Retry-After` when too many
attempts failed.

### Tickets

| Method | Endpoint | Roles | Description |
|---|---|---|---|
| POST | `/api/tickets` | all | Create a ticket (with an AI category prediction when the model is available) |
| GET | `/api/tickets` | all | List and filter tickets (customers: their own) |
| GET | `/api/tickets/{ticket_id}` | all | Retrieve a ticket (customers: their own) |
| PATCH | `/api/tickets/{ticket_id}` | admin, assigned agent | Update ticket information |
| DELETE | `/api/tickets/{ticket_id}` | admin | Delete a ticket and its history |
| PUT | `/api/tickets/{ticket_id}/assignment` | admin | Assign, reassign or unassign |
| POST | `/api/tickets/{ticket_id}/claim` | agent | Claim an unassigned ticket |
| PATCH | `/api/tickets/{ticket_id}/status` | admin, assigned agent | Change the status |
| GET | `/api/tickets/{ticket_id}/history` | admin, agent | Ticket activity history |
| GET | `/api/tickets/{ticket_id}/ai-explanation` | admin, agent | Why the model ranked its prediction above the runner-up |
| POST | `/api/tickets/{ticket_id}/ai-feedback` | admin, assigned agent | Accept or correct the AI suggestion ([Reviewing a suggestion](#reviewing-a-suggestion-staff-only)) |
| GET | `/api/tickets/{ticket_id}/ai-feedback` | admin, agent | The ticket's AI review history, newest first |

Ticket listing supports pagination (`skip`, `limit` up to 100), status,
priority, category and text-search filters, and, for staff, the
`assigned_to` filter (`me`, `none` or a user ID). Every list response has an
`X-Total-Count` header with the number of matching tickets. Details are in
[Ticket Assignment and Agent Workflow](#ticket-assignment-and-agent-workflow).

### Analytics (admin and agent)

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/analytics/summary` | Ticket totals by status |
| GET | `/api/analytics/operations` | Category, prediction and priority distributions and daily trends |
| GET | `/api/analytics/model-performance` | Bitext benchmark evaluation of the model, with its disclaimer |
| GET | `/api/analytics/model-status` | Whether the AI model is loaded, its version and the threshold |
| GET | `/api/analytics/ai-feedback` | AI feedback monitoring (agent agreement, not accuracy); filter with `model_version=<version>` or `unrecorded_version=true` (not both) |

### Administration (admin only)

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/admin/users` | List, search and filter users |
| GET | `/api/admin/users/{user_id}` | Retrieve a user |
| POST | `/api/admin/users` | Create a user |
| PATCH | `/api/admin/users/{user_id}/role` | Change a user's role |
| PATCH | `/api/admin/users/{user_id}/status` | Activate or deactivate a user |

Request and response details, security rules and error responses are in
[Admin User Management](#admin-user-management).

### Example: Create a Ticket

Endpoint:

`POST /api/tickets`

Request body:

```json
{
  "title": "Card payment not working",
  "description": "My debit card payment was declined. Which payment methods do you accept?",
  "priority": "High"
}
```

Example response fields for staff (customers receive the same ticket
without any of the prediction fields):

```json
{
  "id": 1,
  "title": "Card payment not working",
  "category": null,
  "predicted_category": "PAYMENT",
  "prediction_confidence": 0.984,
  "prediction_model_version": "bitext-char-lr-2026.11.16",
  "ai_suggestion": {
    "status": "suggested",
    "category": "PAYMENT",
    "score": 0.984,
    "min_confidence": 0.7,
    "model_version": "bitext-char-lr-2026.11.16",
    "message": "AI suggestion. Staff confirm the final category."
  },
  "priority": "High",
  "status": "Open"
}
```

### Example: Agent Category Correction

Endpoint:

`PATCH /api/tickets/1`

Request body:

```json
{
  "category": "PAYMENT",
  "expected_version": 2
}
```

The corrected category is stored independently of the original AI
prediction. Only an administrator or the agent the ticket is assigned to may
edit it. `expected_version` is optional on this endpoint; when given, the
edit is rejected with `409` if the ticket changed in the meantime.

### Example: Review an AI Suggestion

Endpoint:

`POST /api/tickets/1/ai-feedback`

Request body (accept):

```json
{
  "decision": "accepted",
  "expected_version": 2
}
```

Request body (correct):

```json
{
  "decision": "corrected",
  "corrected_category": "Technical issue",
  "expected_version": 2
}
```

The response is the updated ticket (`StaffTicketRead`) with its new
`category`, `version` and `ai_feedback`. Errors: `401` (not signed in),
`403` (customer, or staff who do not manage the ticket), `404`, `409` (stale
`expected_version`, or "This ticket has no AI suggestion to review."), `422`
(invalid body, or a correction equal to the suggestion) and `503` ("AI
review is currently unavailable." when the model's labels cannot be read to
classify a correction).

### Input Limits and Request Errors

Text is trimmed of leading and trailing whitespace **before** its length is
checked. Lengths are in characters (Unicode code points).

| Input | Limit |
|---|---|
| Ticket `title` | 3 to 200 characters |
| Ticket `description` | 5 to 10,000 characters |
| Ticket `requester_name`, `category` | at most 100 characters |
| Message `content` | 1 to 10,000 characters |
| Any HTTP request body | at most 131,072 bytes (128 KiB) |

NUL characters (`\u0000`) are rejected in ticket text and messages. Ticket
descriptions longer than 10,000 characters that were stored before this limit
can still be read, and the ticket's other fields can still be edited.

| Status | When | Response body |
|---|---|---|
| `400` | `Content-Length` is not a plain number, or several differ | `{"detail": "Invalid Content-Length header."}` |
| `413` | The request body is larger than 128 KiB | `{"detail": "Request body is too large."}` |
| `422` | A value is missing, of the wrong type or outside its limits, or the JSON is malformed | `{"detail": [...]}` |

The body limit applies to every endpoint, including sign-in, whether the size
is declared in `Content-Length` or the body is streamed. It is checked before
authentication, so an oversized request is answered with `413` even without a
token, and no handler or database work runs. On HTTP/1.x the `400` and `413`
responses close the connection. (Uvicorn itself rejects most malformed
`Content-Length` headers with a plain-text `400` before the application sees
them.)

Each entry of a `422` list has `type`, `loc`, `msg` and sometimes `ctx`.
**Submitted values are never echoed back** (there is no `input` field).
`loc` names the rejected field; for an unexpected field that is the name the
client sent, shortened to 200 characters. At most 100 entries are listed; if
there were more, the first 100 are returned with the header
`X-Validation-Errors-Truncated: true`.

There is **no time limit on receiving a request body**: protection against
slow clients has to come from a reverse proxy in front of the application.

## Ticket Assignment and Agent Workflow

The workflow rules live in `app/services/ticket_workflow.py`; the design
(transactions, locking, history) is described in
[docs/architecture.md](docs/architecture.md#15-ticket-assignment-and-agent-workflow).

### Roles

| Capability | Administrator | Agent | Customer |
|---|---|---|---|
| Create tickets | Yes | Yes | Yes |
| See tickets | All | All | Own only |
| See who a ticket is assigned to | Yes | Yes | No (only whether it is assigned) |
| Assign, reassign, unassign | Yes | No | No |
| Claim an unassigned ticket | No | Yes | No |
| Edit a ticket or change its status | Any ticket | Tickets assigned to them | No |
| Delete a ticket | Yes | No | No |
| Read ticket history | Yes | Yes | No |
| Read AI explanations | Yes | Yes | No |

Only **active** users with the role `agent` can be assigned tickets.
Administrators manage tickets but are never assignees.

### Assignment and reassignment

```http
PUT /api/tickets/12/assignment
Authorization: Bearer <admin-access-token>
Content-Type: application/json

{"assigned_to_user_id": 7, "expected_version": 3}
```

- Assigns an unassigned ticket, or reassigns it to another agent.
- `{"assigned_to_user_id": null, "expected_version": 4}` unassigns it. Both
  fields are required; `null` must be sent explicitly.
- Unassigning an **In Progress** ticket returns it to **Open**.
- Repeating the current assignment changes nothing (`200`, no history, no
  version change).
- The assignee must be an active agent, otherwise `422`
  `{"detail": "Assignee must be an active agent."}`.

### Agent claim

```http
POST /api/tickets/12/claim
Authorization: Bearer <agent-access-token>
Content-Type: application/json

{"expected_version": 3}
```

An agent may claim a ticket that is **unassigned** and **Open** or **In
Progress**; it is assigned to them. If another agent claimed it first the
response is `409 {"detail": "Ticket is already assigned."}`, and a Resolved
ticket gives `409 {"detail": "Resolved tickets cannot be claimed."}`. The
frontend never retries a claim automatically; it offers to reload the
ticket.

### Status transitions

`PATCH /api/tickets/{ticket_id}/status` with `{"status": "...",
"expected_version": n}`, or a `status` field in a ticket edit:

| From | To | Requires an assignee |
|---|---|---|
| Open | In Progress | Yes |
| Open | Resolved | Yes |
| In Progress | Open | No |
| In Progress | Resolved | No |
| Resolved | In Progress | Yes |

Any other change, including **Resolved to Open**, is rejected with `409`.
Only an administrator or the assigned agent may change the status.

### Concurrency and versions

Every ticket has a `version`, returned to staff. The assignment, claim and
status endpoints require `expected_version`, the version the client last
read. If the ticket changed since, the response is
`409 {"detail": "The ticket was changed by someone else. Reload and try again."}`
and nothing is written. Reload the ticket and decide again.

### Ticket history

`GET /api/tickets/{ticket_id}/history` (administrators and agents) returns
the ticket's events, oldest first:

```json
[
  {"id": 1, "ticket_id": 12, "event_type": "created", "actor_user_id": 5,
   "from_assignee_id": null, "to_assignee_id": null, "from_status": null,
   "to_status": null, "reason": null, "created_at": "2026-11-24T04:37:42.337090"},
  {"id": 2, "ticket_id": 12, "event_type": "assigned", "actor_user_id": 1,
   "from_assignee_id": null, "to_assignee_id": 7, "from_status": null,
   "to_status": null, "reason": null, "created_at": "2026-11-24T04:40:03.112954"}
]
```

Event types: `created`, `assigned` (including claims), `reassigned`,
`unassigned` and `status_changed`. Events contain user IDs, never names or
emails. Timestamps are UTC. Tickets created before revision `0003` have no
history until they next change.

### User deactivation and automatic unassignment

Deactivating an account (`PATCH /api/admin/users/{id}/status` with
`{"is_active": false}`), or changing an agent's role to `admin` or
`customer`, unassigns that user's **Open** and **In Progress** tickets in
the same transaction. In Progress tickets return to Open, and each change
is recorded in the history with the reason `assignee_deactivated` or
`assignee_role_changed`. **Resolved** tickets keep their assignee.
Reactivating the account does not restore assignments.

### Customer privacy

Customers receive a reduced ticket model: `is_assigned` tells them whether
someone is handling the request, but no assignee ID, name, assignment time
or version is ever returned, and no AI prediction data
(`predicted_category`, `prediction_confidence`,
`prediction_model_version`, `ai_suggestion`). A customer requesting another user's ticket
receives `404`, the same as for a ticket that does not exist, and the
`assigned_to` filter and the history endpoint are refused.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Harshpatil3640/resolveai-support-ticket-system.git

cd resolveai-support-ticket-system
```

### 2. Create a virtual environment

Windows:

```cmd
python -m venv .venv

.venv\Scripts\activate
```

### 3. Install dependencies

```cmd
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

Then set up the database. For a brand-new database run `alembic upgrade head`.
If you already have a `resolveai.db` from before Alembic was introduced, follow
[Database Setup and Migrations](#database-setup-and-migrations) instead.

### 4. Download the dataset

The dataset is not included in this repository.

Download the CSV from the official Hugging Face dataset page:

https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset

Create the raw-data directory:

```cmd
mkdir data\raw
```

Place the downloaded CSV inside `data/raw/` using this exact filename:

```text
Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv
```

### 5. Inspect and prepare the dataset

```cmd
python -m ml.inspect_dataset

python -m ml.prepare_dataset
```

### 6. Run model experiments

```cmd
python -m ml.train_baseline

python -m ml.train_char_baseline

python -m ml.train_hybrid_baseline
```

### 7. Train and evaluate the selected model

```cmd
python -m ml.evaluate_final_model
```

This command:
- Combines training and validation datasets.
- Trains the selected character-level classifier.
- Evaluates it on the untouched test dataset.
- Saves evaluation metrics and the confusion matrix.
- Generates the model artifact locally.

The generated model is used by the FastAPI predictor only once it is
authorised by the committed manifest; see
[Provisioning the model artifact](#provisioning-the-model-artifact). Without
it the application still runs, without AI suggestions.

### 8. Run the FastAPI application

Configure `.env` first (see [Configuration](#configuration)); at minimum
`SECRET_KEY` must be set.

**Development** (auto-reload on code changes, API documentation enabled):

```cmd
python -m uvicorn app.main:app --reload
```

Open the API documentation:

http://127.0.0.1:8000/docs

Authenticate with an account created as described in
[Creating the First Administrator](#creating-the-first-administrator), then use
the protected endpoints. The web frontend is served at
http://127.0.0.1:8000/ (sign in, then the role-specific dashboard opens).

**Production-style local run** (no auto-reload, one worker process):

```cmd
set APP_ENV=production
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

(PowerShell: `$env:APP_ENV = "production"`; or set `APP_ENV=production` in
`.env`.) With `APP_ENV=production`, `/docs`, `/redoc` and `/openapi.json`
are disabled unless `ENABLE_API_DOCS=true`. Keep `--workers 1`: the login
rate limiter keeps its counters in the worker's memory (see
[Login Rate Limiting](#login-rate-limiting-and-authentication-hardening)). `--host 0.0.0.0` listens on every
network interface, so other machines on the network can reach the server;
use `--host 127.0.0.1` to keep it local. `--reload` must not be used in
production: it watches the source tree and restarts the server on changes.

**Why one worker with SQLite:** SQLite allows only one writer at a time for
the whole database file. ResolveAI's protected changes (for example "at least
one active administrator must remain", ticket claims and assignments) take
that write lock with `BEGIN IMMEDIATE` (`app/db/locking.py`). Within one
worker process, concurrent requests simply wait for the lock. With several
worker processes they also compete for it across processes, so under load
requests wait up to SQLite's busy timeout and then fail with "database is
locked". One worker already serves requests concurrently on its thread pool,
which is plenty for this application. More workers would only make sense
with a client/server database, and ResolveAI does not support one yet.

The application never migrates the database at start-up. Apply migrations
explicitly with `alembic upgrade head` (see
[Database Setup and Migrations](#database-setup-and-migrations)).

## Configuration

Settings are read from environment variables, or from the git-ignored `.env`
file in the project root. Variables set in the real environment take
precedence over `.env`. `.env.example` lists every variable; copy it to `.env`
and fill in `SECRET_KEY`. All settings are validated at start-up
(`app/core/settings.py`). An invalid value stops the application with a
message that names the variable but never shows its value.

| Variable | Default | Accepted values |
|---|---|---|
| `SECRET_KEY` | *(required)* | At least 32 characters. Generate one with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | Integer from 1 to 525600 (one year). |
| `APP_ENV` | `development` | `development`, `test` or `production` (not case-sensitive). |
| `DATABASE_URL` | `resolveai.db` in the project root | A SQLAlchemy URL. A relative SQLite path such as `sqlite:///data/resolveai.db` is resolved against the project root. |
| `ENABLE_API_DOCS` | enabled in development and test, disabled in production | `true` or `false` (also `1`/`0`, `yes`/`no`, `on`/`off`). |
| `LOG_FORMAT` | `text` | `text` or `json`. Reserved; not applied yet. |
| `LOGIN_RATE_LIMIT_ENABLED` | `true` | `true` or `false` (same spellings as `ENABLE_API_DOCS`). `false` in production logs a warning at start-up. |
| `LOGIN_RATE_LIMIT_MAX_ATTEMPTS` | `5` | Integer from 1 to 1000. Failed sign-ins per client IP + account per window. |
| `LOGIN_RATE_LIMIT_IP_MAX_ATTEMPTS` | `20` | Integer from 1 to 10000. Failed sign-ins per client IP (IPv6: per /64) per window. |
| `LOGIN_RATE_LIMIT_ACCOUNT_MAX_ATTEMPTS` | `20` | Integer from 1 to 10000. Failed sign-ins per account per window. |
| `LOGIN_RATE_LIMIT_WINDOW_SECONDS` | `300` | Integer from 1 to 86400. Length of each window. |
| `PASSWORD_HASH_MAX_CONCURRENCY` | `4` | Integer from 1 to 64. Argon2 operations allowed at once per process (about 64 MiB each). |
| `AI_CATEGORY_MIN_CONFIDENCE` | `0.70` | Decimal from 0 to 1. Lowest (uncalibrated) model score shown to staff as an AI category suggestion; see [Confidence threshold and abstention](#confidence-threshold-and-abstention). |

An empty value means "use the default", except for `SECRET_KEY`, which must be
set.

**`DATABASE_URL`.** The application and Alembic resolve the same URL, so
`alembic upgrade head` migrates the database the application uses.
`alembic -x db_url=...` still overrides it for a single command (for example
to rehearse a migration on a copy). Migrations do not need `SECRET_KEY`.
Making the URL configurable does **not** mean other databases are supported:
ResolveAI currently supports **SQLite only**. The migration checks, the
provisioning scripts and the concurrency handling are SQLite-specific, and no
PostgreSQL driver is installed. The URL is never printed, because it may
contain a password.

## Login Rate Limiting and Authentication Hardening

### How sign-in attempts are limited

Every attempt on `POST /api/auth/login` is counted in three independent
buckets (`app/core/rate_limit.py`):

| Bucket | Key | Default limit |
|---|---|---|
| `pair` | client IP + account | 5 failed attempts per 300 s |
| `ip` | client IP (IPv4 address; IPv6 grouped by /64) | 20 failed attempts per 300 s |
| `account` | account (normalised email) | 20 failed attempts per 300 s |

- The attempt is **reserved before** the database is queried or a password
  is hashed, in one atomic step: if any bucket is full the request is
  refused, otherwise it is counted in all three at once. Simultaneous
  requests therefore cannot get past the limit.
- A refused attempt gets `429 {"detail": "Too many sign-in attempts. Please
  try again later."}` with `Retry-After: <seconds>`, the longest wait among
  the full buckets. It never touches the database or Argon2, and the
  response is identical for existing and unknown accounts. While a bucket is
  full, even the correct password is refused.
- A **failed** attempt stays counted. A **successful** sign-in clears the
  `pair` bucket and returns its own slot to the `ip` and `account` buckets;
  their earlier failures stay counted, so they count failures only and
  ordinary sign-ins never lock anyone out. A server error (`500`) is not
  counted.
- Windows are fixed per bucket: a window starts with the bucket's first
  counted attempt and lasts `LOGIN_RATE_LIMIT_WINDOW_SECONDS`.
- Accounts are keyed by an HMAC-SHA256 digest of the normalised email (key
  derived from `SECRET_KEY`); raw emails are never stored. Changing case or
  adding spaces does not create a new bucket.
- At most 10,000 buckets are kept. Expired buckets are removed on every
  attempt; if the store is still full, the oldest buckets (closest to
  expiring) are evicted. Memory stays at a few megabytes.

The sign-in page shows, for example, "Too many sign-in attempts. Please try
again in 5 minutes." using `Retry-After`.

### Equal-cost responses

Every rejected sign-in costs one Argon2 verification: an unknown email is
checked against a dummy hash computed once at start-up, a deactivated
account's password is verified before the account is rejected, and an
unrecognised stored hash falls back to the dummy hash (and returns `401`, not
`500`). Response times therefore do not reveal which emails have accounts.

### Argon2 memory

Argon2id (pwdlib's defaults, unchanged: 64 MiB, 3 passes, 4 lanes) runs at
most `PASSWORD_HASH_MAX_CONCURRENCY` times at once per process, for hashing
and verification alike. The default of 4 bounds Argon2 memory to about
**256 MiB** (4 x 64 MiB). Further requests wait their turn. Raise it only if
the server has memory to spare: 8 is about 512 MiB, 16 about 1 GiB.

### Deployment limitations

- **One worker.** Counters live in the worker process's memory. With
  `--workers N` each worker counts separately, so the effective limits are
  up to N times higher. The documented deployment uses one worker (SQLite
  requires it anyway); a shared store (for example Redis) is needed before
  running more.
- **Restarts reset the counters.** A restart forgives every failed attempt.
- **Lock-out of real users.** The per-account limit means someone who knows
  an email address can block sign-ins to that account for up to one window
  by failing 20 times from different addresses. The limit is set well above
  the per-client limit to make this harder.
- **Distributed attacks.** Attackers with many IP addresses are slowed down
  per account but not stopped. MFA is not implemented.

### Reverse proxies and the client IP

The application uses only `request.client.host` and never reads
`X-Forwarded-For` itself. Uvicorn replaces the client address with the
`X-Forwarded-For` value **only** for connections from an address listed in
`--forwarded-allow-ips` (default `127.0.0.1`).

- **No proxy:** nothing to configure. Forwarded headers sent by remote
  clients are ignored. Uvicorn does trust them from `127.0.0.1` by default
  (so a proxy on the same host works without flags), which means a process
  on the server itself can choose its client address; add
  `--no-proxy-headers` if nothing local should be able to.
- **Behind a reverse proxy** (nginx, Caddy, a load balancer): list the
  proxy's own address(es) explicitly, and make the proxy **overwrite**
  (not append to) `X-Forwarded-For`:

  ```cmd
  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --proxy-headers --forwarded-allow-ips=10.0.0.5
  ```

  ```nginx
  proxy_set_header X-Forwarded-For $remote_addr;
  proxy_set_header X-Forwarded-Proto $scheme;
  ```

- **Never use `--forwarded-allow-ips="*"`.** Any client could then choose
  its own IP address and avoid the per-IP limits.
- A proxy whose address is not trusted makes every client look like the
  proxy, so all users share one IP bucket (20 failures from anyone block
  everyone). Configure the trusted address before going live.

### Production recommendations

- Keep `LOGIN_RATE_LIMIT_ENABLED=true` (the default).
- Run one Uvicorn worker, behind a reverse proxy that terminates HTTPS, with
  the proxy's address in `--forwarded-allow-ips`.
- Also limit request rates at the proxy if possible; the application limits
  sign-ins only.
- Send the audit log (below) to monitoring, and alert on bursts of
  `login.failure` and `login.rate_limited`.

## Database Setup and Migrations

The schema is managed with Alembic migrations in `alembic/versions/`:

| Revision | Change |
|---|---|
| `0001` | Baseline schema (`users`, `tickets`, `revoked_tokens`) |
| `0002` | `users.token_version` (session invalidation) |
| `0003` | Ticket assignment (`assigned_to_user_id`, `assigned_at`), ticket `version`, and the `ticket_events` history table |
| `0004` | The `ticket_messages` conversation table |
| `0005` | The `notifications` table |
| `0006` | `tickets.prediction_model_version` |
| `0007` | `tickets.prediction_min_confidence` and the `ticket_ai_feedback` review table |

The current code requires the database to be at the head revision, `0007`.
Check a database with `alembic current`.

**Upgrading an existing database to `0007`:** stop the application, back up
the database and verify the backup, rehearse the upgrade (and the downgrade)
on a copy, then run `alembic upgrade head`. No table is rebuilt; existing
tickets keep every value and receive `NULL` for the new threshold (no
threshold is inferred for historical predictions), and no review is created
for any existing ticket. Never downgrade a database that holds reviews
without a backup: downgrading discards every review and every recorded
threshold. See
[docs/database-migrations.md](docs/database-migrations.md#9-upgrading-an-existing-database-to-0007).

**Historical (Phase 7) — upgrading a database that is still below `0003`:**
this is not the current upgrade procedure (that is the `0007` procedure
above); it applies only to a database that has not yet reached `0003`. Such
a database is upgraded by the same `alembic upgrade head`, after a backup.
Existing users and tickets are preserved unchanged; existing tickets start
unassigned at version 1 with no history. The full historical procedure,
including verification and recovery, is in
[docs/database-migrations.md](docs/database-migrations.md#8-upgrading-an-existing-database-to-0003).

Brand-new database:

```cmd
alembic upgrade head
```

Existing database created before Alembic (back it up first):

```cmd
python -m app.db.check_baseline
python -m app.db.check_baseline --stamp
alembic upgrade head
```

The check is read-only and refuses to stamp if the schema differs from the
baseline. Inspect the state with `alembic current` and create new migrations
with `alembic revision --autogenerate -m "message"`.

Migrations are always an explicit step; nothing runs them automatically.
The provisioning scripts (`python -m app.scripts.create_admin` and
`python -m app.scripts.create_agent`) require the database to already be at
the Alembic head revision, with exactly the schema the migrations produce, and
stop, without changing anything, if it is not.
SQL generated offline with `--sql` skips the baseline's safety check, so never
apply it to an existing database.

Full procedure, exit codes and troubleshooting:
[docs/database-migrations.md](docs/database-migrations.md).

## Creating the First Administrator

ResolveAI has no default administrator account and no public sign-up for
administrators. The first administrator is created once, from the server's
command line, after the database has been migrated:

```cmd
python -m app.scripts.create_admin
```

The script:

1. Checks, read-only, that the database is at the Alembic head revision with
   the expected schema. It never runs migrations.
2. Refuses to continue if **any** administrator account already exists,
   active or inactive, before asking for any input.
3. Asks for the administrator's name and email, then for a password twice
   (hidden input, 12 to 128 characters).
4. Creates the account with the `admin` role and prints its ID, name, email
   and role. Passwords and password hashes are never printed, including in
   database error messages: the application engine hides SQL parameters,
   and the scripts print only a short sanitised diagnostic.

It exits with code `0` on success and `1` otherwise.

**Concurrency (SQLite only).** If two bootstraps run at the same time, at
most one administrator is created: the script re-counts administrators
inside its write transaction and commits only if there is exactly one. This
relies on SQLite allowing a single writer at a time. It is **not**
guaranteed on PostgreSQL or other databases; moving to one will require an
explicit lock or constraint for the bootstrap.

**Why only from the command line?** An HTTP endpoint that creates the first
administrator would be reachable by anyone who finds the server before the
real owner does. Requiring local access to the server and its database means
only an operator who already controls the deployment can create the first
administrator. Once one exists, the script permanently refuses to run.

**Further administrators**, agents and customers are created by an existing,
signed-in administrator through `POST /api/admin/users` (see
[Admin User Management](#admin-user-management)). Support agents can still be
created locally with `python -m app.scripts.create_agent`.

Choose a strong, unique password when prompted. Never commit credentials,
and never share the administrator's password.

### Resetting an agent's password

```cmd
python -m app.scripts.reset_agent_password
```

The script checks the database is at the Alembic head revision before asking
for anything, finds the agent by email (ignoring case) and only resets
accounts with the agent role. The new password is saved and every existing
session for the account is signed out (its token version is incremented) in
a single transaction, so either both changes happen or neither does.

### Password rules

Passwords must be 12 to 128 characters long. The limits are enforced by the
shared user service (`app/services/user_service.py`), whatever the caller.
HTTP request schemas that accept a password (such as the admin create-user
request) must also declare `max_length=128`, so oversized values are rejected
before hashing.

## Admin User Management

The admin user-management API (`app/api/routes/admin.py`, mounted at
`/api/admin`) lets an active administrator manage accounts over HTTP. The
business rules live in the shared user service
(`app/services/user_service.py`); the design of the protected transactions is
described in [docs/architecture.md](docs/architecture.md#14-admin-user-management).

### Roles

| Role | Stored value | User-management API |
|---|---|---|
| Administrator | `admin` | Allowed while the account is active |
| Support agent | `agent` | Forbidden (`403`) |
| Customer | `customer` | Forbidden (`403`) |

Role values are lowercase and case-sensitive (`"Admin"` is rejected). A stored
role the application does not recognise is denied by default.

### Authentication and authorisation

Every endpoint under `/api/admin` requires an access token from
`POST /api/auth/login` (form fields `username` = email, and `password`),
sent as `Authorization: Bearer <access-token>`. In Swagger UI
(`http://127.0.0.1:8000/docs`) use the **Authorize** button.

| Situation | Status | Response body |
|---|---|---|
| No `Authorization` header | `401` | `{"detail": "Not authenticated"}` |
| Invalid, expired or revoked token, inactive account, or a token issued before the account's sessions were invalidated | `401` | `{"detail": "Could not validate credentials."}` |
| Valid token, but the account is not an administrator | `403` | `{"detail": "You do not have permission to perform this action."}` |

`401` responses include the header `WWW-Authenticate: Bearer`. Authorisation is
checked before the request is validated, so a non-administrator receives `403`
(never `422`) and cannot use validation errors to probe the API. The
administrator requirement is attached to the whole router, so any endpoint
added to it later is protected too.

The user and role are loaded from the database on every request; the role is
never read from the token.

### Response model

Every endpoint that returns a user uses the same model:

```json
{
  "id": 3,
  "name": "Jordan Example",
  "email": "jordan.example@example.com",
  "role": "agent",
  "is_active": true,
  "created_at": "2026-11-23T05:12:16.456996"
}
```

`password`, `password_hash` and `token_version` are never returned.

### `GET /api/admin/users` — list, search and filter users

Query parameters (all optional):

| Parameter | Type | Default | Rules |
|---|---|---|---|
| `skip` | integer | `0` | Number of matching users to skip; must be `0` or greater |
| `limit` | integer | `20` | Page size, `1` to `100` |
| `search` | string | none | `1` to `200` characters; case-insensitive substring match on **name or email** |
| `role` | `admin` \| `agent` \| `customer` | none | Exact role filter |
| `is_active` | boolean | none | `true` for active accounts, `false` for deactivated accounts |

- Filters combine with AND, for example `role=agent&is_active=false`.
- `search` is trimmed. A value of only spaces is ignored, but an empty value
  (`search=`) is rejected with `422`. `%` and `_` match literally; they are
  not wildcards.
- Results are ordered newest first by `created_at`, then by `id` (both
  descending), so pages are stable even when accounts share a creation time.
- `total` is the number of users matching the filters before `skip` and
  `limit` are applied.

Example request:

```http
GET /api/admin/users?search=example.com&role=agent&is_active=true&skip=0&limit=20
Authorization: Bearer <admin-access-token>
```

Response `200 OK`:

```json
{
  "items": [
    {
      "id": 3,
      "name": "Jordan Example",
      "email": "jordan.example@example.com",
      "role": "agent",
      "is_active": true,
      "created_at": "2026-11-23T05:12:16.456996"
    }
  ],
  "total": 1,
  "skip": 0,
  "limit": 20
}
```

Errors: `401`, `403`, and `422` for an out-of-range `skip` or `limit`, an
empty or over-long `search`, an unknown `role` or a non-boolean `is_active`.

### `GET /api/admin/users/{user_id}` — retrieve a user

`user_id` must be a positive integer.

```http
GET /api/admin/users/3
Authorization: Bearer <admin-access-token>
```

Response `200 OK`: the user (see [Response model](#response-model)).

Errors: `401`, `403`, `404 {"detail": "User not found."}`, and `422` if
`user_id` is not a positive integer.

### `POST /api/admin/users` — create a user

Request body (all four fields are required; there is no default role):

| Field | Rules |
|---|---|
| `name` | Trimmed; 1 to 100 characters |
| `email` | Trimmed and lowercased; at most 255 characters; exactly one `@` with text on both sides and no spaces; unique, compared case-insensitively |
| `password` | 12 to 128 characters; kept exactly as typed (spaces are **not** trimmed) |
| `role` | `admin`, `agent` or `customer` |

Any other field (for example `is_active`, `password_hash` or
`token_version`) is rejected with `422`. New accounts are always active.

```http
POST /api/admin/users
Authorization: Bearer <admin-access-token>
Content-Type: application/json

{
  "name": "Jordan Example",
  "email": "Jordan.Example@example.com",
  "password": "<a 12-128 character password>",
  "role": "agent"
}
```

Response `201 Created`: the new user, with the email stored as
`jordan.example@example.com`.

Errors:

| Status | When | Body |
|---|---|---|
| `401` / `403` | See [Authentication and authorisation](#authentication-and-authorisation) | |
| `403` | The acting administrator was demoted or deactivated after the request was authorised (re-checked inside the creating transaction; nothing is created) | `{"detail": "You do not have permission to perform this action."}` |
| `409` | An account with this email already exists (any letter case) | `{"detail": "An account with this email already exists."}` |
| `422` | Field missing, wrong type, out of range, or not permitted | FastAPI validation list (see [Validation errors](#validation-errors)) |
| `422` | The email address is not valid | `{"detail": "A valid email address is required."}` |

### `PATCH /api/admin/users/{user_id}/role` — change a user's role

```http
PATCH /api/admin/users/3/role
Authorization: Bearer <admin-access-token>
Content-Type: application/json

{"role": "customer"}
```

Response `200 OK`: the updated user.

- The change applies **immediately**, including to tokens the user already
  holds: a promoted user can use the admin API with their existing token,
  and a demoted administrator receives `403` on their next request. A role
  change does not sign the user out.
- Setting the role the user already has is a no-op: `200`, nothing is
  written and nothing is logged.
- Changing an **agent** to `admin` or `customer` unassigns their Open and
  In Progress tickets in the same transaction (see
  [User deactivation and automatic unassignment](#user-deactivation-and-automatic-unassignment)).

Errors:

| Status | When | Body |
|---|---|---|
| `401` / `403` | See [Authentication and authorisation](#authentication-and-authorisation); `403` also if the acting administrator lost access before the change | `{"detail": "You do not have permission to perform this action."}` |
| `404` | No such user | `{"detail": "User not found."}` |
| `409` | `user_id` is the acting administrator | `{"detail": "Administrators cannot change their own role."}` |
| `409` | The change would demote the last active administrator | `{"detail": "At least one active administrator must remain."}` |
| `422` | Missing or unknown `role`, extra fields, or invalid `user_id` | FastAPI validation list |

### `PATCH /api/admin/users/{user_id}/status` — activate or deactivate a user

`is_active` must be a JSON boolean; `"false"`, `0` and similar values are
rejected with `422`.

```http
PATCH /api/admin/users/3/status
Authorization: Bearer <admin-access-token>
Content-Type: application/json

{"is_active": false}
```

Response `200 OK`: the updated user.

- A real status change increments the user's `token_version` in the same
  transaction, so **every token issued before the change stops working**
  (`401`). This also applies to **reactivation**: tokens issued before a
  deactivation never become valid again, and the user must sign in again.
- Repeating the current status is idempotent: `200`, nothing is written,
  `token_version` is not incremented and nothing is logged.
- A deactivated account cannot sign in or use existing tokens.
- A deactivation also unassigns the user's Open and In Progress tickets in
  the same transaction (In Progress returns to Open; Resolved tickets keep
  their assignee). Reactivation does not restore them. See
  [User deactivation and automatic unassignment](#user-deactivation-and-automatic-unassignment).

Errors:

| Status | When | Body |
|---|---|---|
| `401` / `403` | See [Authentication and authorisation](#authentication-and-authorisation); `403` also if the acting administrator lost access before the change | `{"detail": "You do not have permission to perform this action."}` |
| `404` | No such user | `{"detail": "User not found."}` |
| `409` | `user_id` is the acting administrator | `{"detail": "Administrators cannot change their own status."}` |
| `409` | The change would deactivate the last active administrator | `{"detail": "At least one active administrator must remain."}` |
| `422` | Missing or non-boolean `is_active`, extra fields, or invalid `user_id` | FastAPI validation list |

### Administrator safeguards

- **No self-demotion or self-deactivation.** An administrator cannot change
  their own role or status (`409`); another administrator must do it.
- **At least one active administrator always remains.** Demoting or
  deactivating the last active administrator is refused (`409`). Only
  accounts that are active and have the role `admin` count; an inactive
  administrator can be demoted freely.
- **The acting administrator is re-validated.** Each create, role change and
  status change re-checks, inside its protected transaction, that the actor is
  still an active administrator. If a concurrent request removed their access
  after the request was authorised, the change is refused with `403` and
  nothing is written.
- These checks and the write happen in one serialised transaction, so two
  administrators removing each other at the same moment cannot leave the
  system without an active administrator. See
  [docs/architecture.md](docs/architecture.md#14-admin-user-management).

### Why accounts are deactivated, not deleted

The API has no endpoint for deleting users. Deactivation:

- immediately blocks sign-in and revokes every existing token;
- is reversible through the same endpoint;
- keeps the records that refer to the account intact, such as the tickets it
  created (`tickets.created_by_user_id`), and keeps the user IDs in the audit
  log meaningful.

### Validation errors

Request validation failures return `422` in FastAPI's list format, but **the
submitted values are never echoed back** (no `input` field), so a rejected
password or smuggled field never appears in a response (this holds for every
endpoint, see [Input Limits and Request Errors](#input-limits-and-request-errors)):

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": ["body", "password"],
      "msg": "String should have at least 12 characters",
      "ctx": {"min_length": 12}
    },
    {
      "type": "extra_forbidden",
      "loc": ["body", "is_active"],
      "msg": "Extra inputs are not permitted"
    }
  ]
}
```

Rules checked by the user service (such as the email format) return a fixed
message instead: `{"detail": "A valid email address is required."}`.

Unexpected database errors return `500 {"detail": "Internal server error."}`.
The driver's message and SQL are never sent to the client, and the server
logs only a short sanitised diagnostic. If a protected change cannot obtain
the database write lock in time, it also fails with this `500` and changes
nothing.

### Operational limitations

- Protected changes are serialised with SQLite's `BEGIN IMMEDIATE`. PostgreSQL
  row locking is implemented but has **not** been tested against a live
  PostgreSQL server, and PostgreSQL is not a supported production database
  yet.
- While an account is being created, its password is hashed with the SQLite
  write lock held, so other writes wait for that brief period.
- The audit log is a log stream, not a database audit trail (see
  [Audit Logging](#audit-logging)).
- Ticket workflow changes (assignment, claim, status, edits) take the same
  SQLite write lock, so they are serialised with each other and with these
  protected changes; a change that cannot get the lock within the busy
  timeout (5 seconds) fails with `500` and changes nothing.

## Audit Logging

Every successful administrative change and ticket workflow action is
recorded through the dedicated `resolveai.audit` logger
(`app/core/audit_logging.py`), after its transaction has committed, and so
is every sign-in, refused sign-in and sign-out.

### What is logged

Administrative actions (`admin_action` records; every record also contains
`actor_id` and `target_user_id`):

| Action | Logged when | Extra fields |
|---|---|---|
| `user.create` | An account is created | `role`, `is_active` |
| `user.role_change` | A role actually changes | `role_before`, `role_after`, `unassigned_tickets` |
| `user.deactivate` | An active account is deactivated | `is_active_before`, `is_active_after`, `unassigned_tickets` |
| `user.activate` | A deactivated account is reactivated | `is_active_before`, `is_active_after` |

`unassigned_tickets` is the number of tickets unassigned by the change.

Ticket actions (`ticket_action` records; every record also contains
`actor_id` and `ticket_id`):

| Action | Logged when | Extra fields |
|---|---|---|
| `ticket.assign` | A ticket is assigned, reassigned or unassigned | `event_type`, `previous_assignee_id`, `new_assignee_id` |
| `ticket.claim` | An agent claims a ticket | `assignee_id` |
| `ticket.status_change` | A status actually changes (`PATCH` or `/status`) | `status_before`, `status_after` |
| `ticket.delete` | A ticket (and its history) is deleted | (none) |
| `ticket.ai_feedback` | Staff accepted or corrected an AI suggestion (not logged for an identical repeat) | `decision`, `model_version` (never the corrected category or ticket text) |

Authentication events (`auth_event` records):

| Action | Logged when | Fields |
|---|---|---|
| `login.success` | A token is issued | `user_id` |
| `login.failure` | Credentials are rejected (any reason) | `account_digest`, `client` |
| `login.rate_limited` | A sign-in is refused with `429` | `limit` (`pair`, `ip`, `account`, comma-separated), `retry_after`, `account_digest`, `client` |
| `logout` | A token is revoked by its owner | `user_id` |

`account_digest` is the keyed HMAC of the normalised email used by the rate
limiter (32 hex characters). It lets you correlate attempts on one account
without logging the email; someone holding `SECRET_KEY` could test guessed
emails against it, so treat the log as confidential. `login.failure` never
says why a sign-in failed. `client` is the client's IPv4 address or IPv6
/64 network (`unknown` when the client is not an IP address). **IP addresses
are personal data** in many jurisdictions: keep these logs only as long as
security monitoring needs them, and restrict who can read them.

Other rejected requests and no-op changes (same role, status or assignee)
are not logged. A value the application does not recognise (for example a legacy
role) is logged as `unrecognised`. Ticket creation is recorded in the ticket
history rather than the audit log.

Records **never** contain passwords, password hashes, JWTs, names, emails,
ticket titles or descriptions, or request bodies.

Default output (one line per action, on standard error):

```text
2026-11-23T05:12:16.456Z INFO resolveai.audit: admin_action action=user.create actor_id=1 target_user_id=3 role=agent is_active=True
2026-11-23T05:12:16.644Z INFO resolveai.audit: admin_action action=user.deactivate actor_id=1 target_user_id=2 is_active_before=True is_active_after=False unassigned_tickets=2
2026-11-24T04:40:03.115Z INFO resolveai.audit: ticket_action action=ticket.claim actor_id=7 ticket_id=12 assignee_id=7
2026-11-30T09:13:48.704Z INFO resolveai.audit: auth_event action=login.success user_id=1
2026-11-30T09:13:48.717Z INFO resolveai.audit: auth_event action=login.failure account_digest=e91d4b16a7906496abfe5b50a6aca605 client=203.0.113.9
2026-11-30T09:13:49.020Z INFO resolveai.audit: auth_event action=login.rate_limited limit=pair retry_after=300 account_digest=e91d4b16a7906496abfe5b50a6aca605 client=203.0.113.9
```

The same fields are attached to each log record as a dictionary,
`record.admin_action`, `record.ticket_action` or `record.auth_event`, for
handlers or formatters that build structured output themselves.

### Default behaviour

`configure_audit_logging()` runs when `app.main` is imported, at every
application start-up and before every audit record. It is idempotent and
never overrides operator configuration:

- **Output:** if the `resolveai.audit` logger has no handlers, one handler is
  added that writes to standard error (where Uvicorn writes its server log),
  and `propagate` is set to `false` so a root handler does not print each
  record twice.
- **Level:** `INFO`, but only if no level was configured. An explicit level
  (for example `WARNING`) is kept.
- **Timestamps:** UTC ISO-8601 with milliseconds, for example
  `2026-11-23T05:12:16.456Z`, independent of the server's time zone.
- **Operator configuration is respected:** handlers you configure, your level
  and your `propagate` value are never removed or changed, and the default
  handler is never added next to your handlers.
- The logger is re-enabled if a configuration with
  `disable_existing_loggers: true` disabled it.

Without this, Python would drop INFO records from an unconfigured logger, and
Uvicorn's default logging configuration only configures its own loggers.

### Configuring the audit logger

Pass a JSON logging configuration to Uvicorn with `--log-config`. Uvicorn
applies it before it imports the application. A configuration given with
`--log-config` replaces Uvicorn's default logging configuration, so include
handlers for the other logs you need too.

**Send audit records to their own destination**, for example a file collected
by an external log-shipping agent. Save as `logging.json`:

```json
{
  "version": 1,
  "disable_existing_loggers": false,
  "formatters": {
    "audit": {
      "()": "app.core.audit_logging.UtcIsoFormatter",
      "fmt": "%(asctime)s %(levelname)s %(name)s: %(message)s"
    },
    "console": {
      "format": "%(levelname)s %(name)s: %(message)s"
    }
  },
  "handlers": {
    "audit_file": {
      "class": "logging.FileHandler",
      "filename": "audit.log",
      "encoding": "utf-8",
      "formatter": "audit"
    },
    "console": {
      "class": "logging.StreamHandler",
      "stream": "ext://sys.stderr",
      "formatter": "console"
    }
  },
  "root": {"level": "INFO", "handlers": ["console"]},
  "loggers": {
    "resolveai.audit": {
      "level": "INFO",
      "handlers": ["audit_file"],
      "propagate": false
    }
  }
}
```

```cmd
python -m uvicorn app.main:app --log-config logging.json
```

`UtcIsoFormatter` (`app.core.audit_logging.UtcIsoFormatter`) is a standard
`logging.Formatter` whose `%(asctime)s` is UTC ISO-8601. When it is used
through `"()"`, the format string key is `fmt`, not `format`. To feed a
pipeline that reads standard output, replace the file handler with a
`logging.StreamHandler` using `"stream": "ext://sys.stdout"`. `*.log` files are
already ignored by Git.

**Route audit records only through the root logger's handlers** (for example a
single application-wide pipeline). Give the audit logger a `NullHandler` and
`propagate: true`:

```json
{
  "version": 1,
  "disable_existing_loggers": false,
  "formatters": {
    "utc": {
      "()": "app.core.audit_logging.UtcIsoFormatter",
      "fmt": "%(asctime)s %(levelname)s %(name)s: %(message)s"
    }
  },
  "handlers": {
    "pipeline": {
      "class": "logging.StreamHandler",
      "stream": "ext://sys.stdout",
      "formatter": "utc"
    },
    "null": {"class": "logging.NullHandler"}
  },
  "root": {"level": "INFO", "handlers": ["pipeline"]},
  "loggers": {
    "resolveai.audit": {
      "handlers": ["null"],
      "propagate": true
    }
  }
}
```

The `NullHandler` is required: a logger with no handlers at all receives the
default standard-error handler (with `propagate: false`).

**Quieter output:** setting the audit logger's `level` above `INFO` (for
example `"WARNING"`) is respected, but because all audit records are INFO,
it turns the audit log off.

**Reconfiguring after import.** If your code calls
`logging.config.dictConfig` after `app.main` has been imported, the default
handler has already set `propagate` to `false`, and `dictConfig` keeps that
value when the key is omitted. In that case **always state `propagate`
explicitly** for `resolveai.audit`; otherwise, for example, the root-only
configuration above silently drops every audit record.

### What the audit log is not

The audit log is an operational log stream, **not a persistent database audit
trail**. Nothing is stored in the database, the default output on standard
error is kept only if the process manager keeps it, and records are written
after the commit, so a committed change can be missing from the log if the
process stops or logging fails at that moment. If you need durable audit
records, send them to durable storage with your own handler.

## Running Tests

Execute the complete automated test suite from the project root:

```cmd
python -m pytest -q
```

Use `python -m pytest` rather than the bare `pytest` command: running it as a
module puts the project root on the import path, which the tests need to
import `app`. Add `-v` to list every test.

Run only the ticket workflow tests (assignment, claim, status transitions,
history, versioning, privacy and concurrency):

```cmd
python -m pytest tests/test_ticket_workflow.py tests/test_ticket_workflow_api.py tests/test_ticket_history_api.py tests/test_ticket_models.py tests/test_user_ticket_concurrency.py -v
```

Run only the migration tests (every revision, upgrade and downgrade,
including `0003`):

```cmd
python -m pytest tests/test_migrations.py -v
```

Run only the admin user-management API tests (endpoints, safeguards,
concurrency and error handling):

```cmd
python -m pytest tests/test_admin_users_api.py -v
```

Run only the audit-logging tests (default output, operator configuration and
fresh-process scenarios):

```cmd
python -m pytest tests/test_audit_logging.py -v
```

All tests use in-memory or temporary SQLite databases and never touch
`resolveai.db`. The audit tests start fresh Python interpreters to
apply real logging configurations, so they take longer than the others.
As for running the application, `SECRET_KEY` (at least 32 characters) must be
set, normally in `.env` (see `.env.example` and [Configuration](#configuration)).
The configuration tests (`tests/test_configuration.py`) check settings on
explicit values, so they do not depend on your `.env`. Their Alembic checks
run against temporary SQLite files only.

To run the application locally, follow
[8. Run the FastAPI application](#8-run-the-fastapi-application):

```cmd
python -m uvicorn app.main:app --reload
```

AI tests (`tests/test_category_model.py`, `tests/test_ticket_ai_api.py`,
`tests/test_migration_0006.py`) cover checksum verification, missing,
invalid and oversized artifacts, the fixed model path, concurrent first
loads, the inference input (title + description, 2,000-character cap),
abstention, staff-only visibility, start-up without a model, the
benchmark disclaimer and migration `0006`. They use tiny models trained
inside the tests or stand-in objects, never the production artifact (which
CI does not have) and never assert real-world accuracy; the one check
against the production artifact is skipped when it is not provisioned.

AI review and monitoring tests (Phase 13D) cover migration `0007`
(`tests/test_migration_0007.py`), the model (`tests/test_ticket_ai_feedback_models.py`),
the stored threshold and eligibility (`tests/test_ticket_prediction_threshold.py`,
`tests/test_ai_eligibility.py`), prediction checks (`tests/test_prediction_check.py`),
the review service and its SQLite concurrency races
(`tests/test_ai_feedback_service.py`, `tests/test_ai_feedback_concurrency.py`),
schemas and the API (`tests/test_ai_feedback_schemas.py`, `tests/test_ai_feedback_api.py`),
the monitoring figures (`tests/test_ai_feedback_metrics.py`) and both
frontend modules in headless Chrome (`tests/test_frontend_ai_feedback.py`,
`tests/test_frontend_ai_feedback_analytics.py`):

```cmd
python -m pytest tests/test_ai_feedback_service.py tests/test_ai_feedback_concurrency.py tests/test_ai_feedback_api.py tests/test_ai_feedback_metrics.py -v
```

## Reports and Evaluation Artefacts

Aggregate evaluation results and confusion matrices are maintained in the `reports/` directory.

Individual validation and test error records are excluded because they contain original dataset instructions.

## Limitations

- The model is trained using a synthetic/template-based customer-support dataset.
- High performance on this dataset does not establish equivalent real-world performance.
- The validation audit found all 27 dataset intents represented in both training and validation. Therefore, the current evaluation does not measure generalisation to entirely unseen intents.
- The model may perform differently on unfamiliar wording, domain-specific requests, new categories and real customer conversations.
- Prediction probabilities are not calibrated confidence guarantees.
- The 11 labels are e-commerce topics; technical, IT and other helpdesk
  tickets have no matching label and are expected to fall below the
  confidence threshold.
- Staff reviews of AI suggestions are recorded, but they measure agent
  agreement with confident suggestions, not accuracy: real-world accuracy
  has not been measured.
- Production deployment should include evaluation on representative, independently collected customer-support data.

## Dataset Attribution and Licensing

The original dataset is provided by Bitext Innovations.

Dataset: Bitext Customer Support LLM Chatbot Training Dataset

Source:
https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset

Dataset licence: CDLA-Sharing-1.0

The raw and processed dataset files are not redistributed in this repository.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and third-party licensing information.

The root [LICENSE](LICENSE) applies to this project's original code and does not replace the terms applicable to third-party materials.

## Project Status

Implemented:
- JWT authentication
- Ticket management REST API
- SQLite database integration
- Dataset inspection and preparation
- ML model experiments and evaluation
- AI ticket category prediction (checksum-verified, versioned model;
  confidence threshold with abstention; staff-only suggestions)
- Human-in-the-loop category correction
- Role-based access control (`admin`, `agent`, `customer`)
- Admin user management API with administrator safeguards
- Ticket assignment, reassignment and unassignment; agent claim workflow
- Status transition rules, optimistic concurrency (ticket versions) and
  persistent ticket history
- Automatic unassignment when an agent is deactivated or loses the agent role
- Audit logging of administrative and ticket workflow actions (log stream only)
- Login rate limiting (per client IP + account, IP and account), equal-cost
  sign-in failures, bounded Argon2 concurrency and authentication audit
  events
- Web frontend with role-specific dashboards, ticket management and analytics
- Exact, staff-only explanations of AI predictions
- Recorded prediction-time suggestion thresholds; explicit staff
  accept/correct reviews of AI suggestions with an append-only history;
  AI feedback monitoring (agent agreement, not accuracy)
- Alembic migrations through revision `0007` (each database must be
  upgraded explicitly; see [Database Setup and Migrations](#database-setup-and-migrations))
- Automated API and integration tests

Further development:
- Admin user-management page in the web frontend (the API exists)
- A blind, randomly sampled evaluation of the model on real tickets
  (required before any accuracy claim)
- A category scheme covering real tickets, and a reviewed (never
  automatic) retraining workflow
- Concurrency testing of admin and ticket workflow changes against a live
  PostgreSQL server (PostgreSQL is not yet a supported database)
- A persistent (database-backed) audit trail
- Continuous integration (GitHub Actions)

## Author

**Harshvardhan Patil**

GitHub: https://github.com/Harshpatil3640

Repository:
https://github.com/Harshpatil3640/resolveai-support-ticket-system
