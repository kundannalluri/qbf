# QBF Intelligence Platform: Applications & Software Used
**Detailed Breakdown by Model, Architectural Layer, and Engine**

---

## 📖 Project Overview
The **QBF Intelligence Platform** is a research-grade computational system designed for Quantified Boolean Formula (QBF) solving, automated structural feature extraction, machine learning difficulty prediction, intelligent solver portfolio selection, formal certificate generation, and independent proof verification.

This document provides a comprehensive, granular reference of every application, software tool, library, framework, runtime, and algorithmic dependency used in each model across the entire project.

---

## 📑 Table of Contents
1. [Machine Learning & Predictive Models](#1-machine-learning--predictive-models)
   - [1.1. Decision Tree Difficulty Prediction Model](#11-decision-tree-difficulty-prediction-model)
   - [1.2. Random Forest Difficulty Prediction Model](#12-random-forest-difficulty-prediction-model)
   - [1.3. Rule-Based Heuristic Difficulty Predictor Model](#13-rule-based-heuristic-difficulty-predictor-model)
   - [1.4. 17-Dimensional Structural Feature Extractor Model](#14-17-dimensional-structural-feature-extractor-model)
2. [Intelligent Solver Portfolio Selection Models](#2-intelligent-solver-portfolio-selection-models)
   - [2.1. Rule-Based Portfolio Selector Model](#21-rule-based-portfolio-selector-model)
   - [2.2. ML-Based Portfolio Optimization Model](#22-ml-based-portfolio-optimization-model-architecture)
3. [Input Transformation & Semantic Translation Models](#3-input-transformation--semantic-translation-models)
   - [3.1. Natural Language to QBF Conversion Model](#31-natural-language-to-qbf-conversion-model)
   - [3.2. Numerical (Subset-Sum) to SAT/QBF Reduction Model](#32-numerical-subset-sum-to-satqbf-reduction-model)
   - [3.3. Structured Logic & LaTeX to QDIMACS Conversion Model](#33-structured-logic--latex-to-qdimacs-conversion-model)
4. [QBF Solvers & Formal Decision Procedure Models](#4-qbf-solvers--formal-decision-procedure-models)
   - [4.1. Baseline Recursive Exhaustive Solver Model](#41-baseline-recursive-exhaustive-solver-model)
   - [4.2. DepQBF Solver Adapter Model](#42-depqbf-solver-adapter-model)
   - [4.3. CAQE Solver Adapter Model](#43-caqe-solver-adapter-model)
   - [4.4. CADET Solver Adapter Model](#44-cadet-solver-adapter-model)
5. [Certificate & Formal Proof Verification Models](#5-certificate--formal-proof-verification-models)
   - [5.1. Certificate Generation Model](#51-certificate-generation-model)
   - [5.2. Independent Certificate Verification Model](#52-independent-certificate-verification-model)
6. [Relational Database Models (16 SQLAlchemy ORM Entities)](#6-relational-database-models-16-sqlalchemy-orm-entities)
7. [Full-Stack Infrastructure & Application Software Stack](#7-full-stack-infrastructure--application-software-stack)
   - [7.1. Backend Frameworks & Runtimes](#71-backend-frameworks--runtimes)
   - [7.2. Frontend Frameworks & Libraries](#72-frontend-frameworks--libraries)
   - [7.3. Operating System, Automation & Development Tools](#73-operating-system-automation--development-tools)
8. [Comprehensive Software & Library Version Matrix](#8-comprehensive-software--library-version-matrix)

---

## 1. Machine Learning & Predictive Models

### 1.1. Decision Tree Difficulty Prediction Model
* **Purpose & Function:** Performs multi-class classification to categorize incoming QBF formulas into three computational difficulty tiers: `EASY`, `MEDIUM`, or `HARD`. Uses transparent hierarchical decision splits that can be visualized and explained to the user.
* **Component Location:** [`ml/inference/difficulty_predictor.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/ml/inference/difficulty_predictor.py) (`MLPredictor` class)
* **Stored Artifact:** `ml/models/difficulty_decision_tree.pkl`
* **Applications & Software Used:**
  * **scikit-learn (v1.5.0):** Implements `sklearn.tree.DecisionTreeClassifier`. Computes splitting criteria (Gini impurity / Shannon Information Gain). Generates feature importance scores for model explainability (XAI).
  * **NumPy (v1.26.4):** Formats feature vectors into contiguous multi-dimensional `float64` arrays (`np.array([features.to_ml_vector()])`). High-performance vector math during inference.
  * **Pandas (v2.2.2):** Used during training data ingestion, data manipulation, cleaning, and evaluating benchmark distributions.
  * **Joblib (v1.4.2) / Python Pickle:** High-throughput binary serialization and deserialization of the trained model pipeline to/from disk.
  * **Python 3.10+ Standard Library:** `os`, `dataclasses`, `typing`.

---

### 1.2. Random Forest Difficulty Prediction Model
* **Purpose & Function:** Ensemble learning model combining multiple randomized decision trees to deliver robust, variance-reduced difficulty predictions along with calibrated probabilistic confidence scores (`predict_proba`).
* **Component Location:** [`ml/inference/difficulty_predictor.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/ml/inference/difficulty_predictor.py) (`MLPredictor` class)
* **Stored Artifact:** `ml/models/difficulty_random_forest.pkl`
* **Applications & Software Used:**
  * **scikit-learn (v1.5.0):** Implements `sklearn.ensemble.RandomForestClassifier`. Provides bagging, out-of-bag scoring, and Gini-importance metrics across sub-trees.
  * **NumPy (v1.26.4):** Matrix calculations and probability normalization across tree ensembles.
  * **Pandas (v2.2.2):** Feature dataframe management and validation dataset partitioning.
  * **Joblib (v1.4.2) / Python Pickle:** Persistent storage of trained forest weights, parameters, and metadata.
  * **Python 3.10+ Standard Library:** `os`, `dataclasses`, `typing`.

---

### 1.3. Rule-Based Heuristic Difficulty Predictor Model
* **Purpose & Function:** Transparent, deterministic fallback model derived from formal QBF research heuristics. Operates whenever trained ML weights are unavailable or when explainable rule evaluation is required. Evaluates 5 core structural metrics:
  1. **Variable Count:** Search space scale (>500 vars adds +3 score; >100 vars adds +1).
  2. **Quantifier Alternation Depth:** Prefix complexity (>=5 adds +4; >=3 adds +2; >=1 adds +1).
  3. **Universal Variable Ratio:** Adversarial game structure (>0.5 adds +2; >0.2 adds +1).
  4. **Clause-to-Variable Ratio:** Constraint density (>10 adds +2; >4 adds +1).
  5. **Total Clause Count:** Formula bulk (>10,000 clauses adds +2).
  *Threshold Classification:*
  * Score $\ge 7 \rightarrow$ **HARD** (Confidence: 60% – 95%)
  * Score $\ge 3 \rightarrow$ **MEDIUM** (Confidence: 50% – 85%)
  * Score $< 3 \rightarrow$ **EASY** (Confidence: 70% – 90%)
* **Component Location:** [`ml/inference/difficulty_predictor.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/ml/inference/difficulty_predictor.py) (`RuleBasedPredictor` class)
* **Applications & Software Used:**
  * **Python 3.10+ Standard Library:** `dataclasses` (`@dataclass` for `PredictionResult`), `typing` (`Dict`, `List`, `Any`, `Optional`), Built-in mathematical functions (`min`, `round`).

---

### 1.4. 17-Dimensional Structural Feature Extractor Model
* **Purpose & Function:** Extracts a 17-dimensional topological and syntactic feature vector from parsed QBF formulas. This vector forms the mathematical input space for the ML models and portfolio selection engine.
* **Features Extracted:**
  1. `num_variables`: Total variable count
  2. `num_clauses`: Total clause count
  3. `num_universal`: Count of universal quantifier variables ($\forall$)
  4. `num_existential`: Count of existential quantifier variables ($\exists$)
  5. `num_quantifier_blocks`: Number of quantifier alternations/blocks
  6. `num_quantifier_alternations`: Number of quantifier switches
  7. `clause_variable_ratio`: Clauses divided by variables
  8. `avg_clause_length`: Mean literals per clause
  9. `min_clause_length`: Minimum clause width
  10. `max_clause_length`: Maximum clause width
  11. `positive_literals`: Count of unnegated variable occurrences
  12. `negative_literals`: Count of negated variable occurrences
  13. `max_variable_occurrences`: Maximum frequency of any single variable
  14. `min_variable_occurrences`: Minimum frequency of any single variable
  15. `avg_variable_occurrences`: Mean frequency of variable occurrences
  16. `universal_ratio`: Universal variables / total variables
  17. `formula_depth`: Quantifier alternation depth + 1
* **Component Location:** [`qbf_engine/feature_extractor.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/qbf_engine/feature_extractor.py) (`QBFFeatureExtractor` & `QBFFeatureVector`)
* **Applications & Software Used:**
  * **Python 3.10+ Standard Library:** `collections.Counter` (literal frequency tracking), `dataclasses.dataclass`, `typing`.
  * **NumPy (v1.26.4):** Feature array vectorization for downstream ML inference.

---

## 2. Intelligent Solver Portfolio Selection Models

### 2.1. Rule-Based Portfolio Selector Model
* **Purpose & Function:** Implements algorithm portfolio selection. Evaluates the structural properties and predicted difficulty of the formula, scores all installed solvers, and routes the problem to the highest-scoring candidate:
  * **2QBF** ($\le 1$ quantifier alternation, $\le 2$ blocks) $\rightarrow$ **CADET** (Score: 9.0)
  * **HARD** difficulty instances $\rightarrow$ **CAQE** (Score: 8.0)
  * **MEDIUM** difficulty instances $\rightarrow$ **DepQBF** (Score: 8.0)
  * **EASY** difficulty instances $\rightarrow$ **DepQBF** (Score: 7.5)
  * **Small instances** ($\le 30$ variables) $\rightarrow$ **Baseline** (Score: 5.0)
  * **General Fallback** $\rightarrow$ **Baseline** (Score: 3.0)
* **Component Location:** [`ml/inference/portfolio_selector.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/ml/inference/portfolio_selector.py) (`RuleBasedPortfolioSelector` & `PortfolioService`)
* **Applications & Software Used:**
  * **Python 3.10+ Standard Library:** `dataclasses` (`@dataclass` for `PortfolioSelectionResult`), `typing`, list sorting lambdas, candidate scoring dicts.

### 2.2. ML-Based Portfolio Optimization Model (Architecture)
* **Purpose & Function:** Designed architecture for empirical hardness models (EHM) and reinforcement-driven solver selection trained on QBFEVAL/QBFLIB performance logs.
* **Component Location:** [`ml/inference/portfolio_selector.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/ml/inference/portfolio_selector.py) & [`backend/app/models/__init__.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/backend/app/models/__init__.py) (`MLModel`)
* **Applications & Software Used:**
  * **scikit-learn (v1.5.0):** Classifier/Regressor portfolio selectors.
  * **Joblib (v1.4.2):** Model serialization.
  * **PostgreSQL (v14+):** Historical decision tracking.

---

## 3. Input Transformation & Semantic Translation Models

### 3.1. Natural Language to QBF Conversion Model
* **Purpose & Function:** Interprets natural language queries (e.g. *"Does every possible value of x have a corresponding y?"*, *"For all x there exists y such that..."*) and transforms them into formal quantified Boolean formulas in QDIMACS CNF.
* **Component Location:** [`qbf_engine/input_converter.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/qbf_engine/input_converter.py) (`NaturalLanguageConverter` class)
* **Applications & Software Used:**
  * **Python 3.10+ Regular Expressions (`re` module):** Pattern compilation and semantic token extraction.
  * **Python Standard Library:** `dataclasses`, `typing`, string formatting.

### 3.2. Numerical (Subset-Sum) to SAT/QBF Reduction Model
* **Purpose & Function:** Translates numerical NP-complete problems (e.g. *"Numbers: 2,4,6,8. Is there a subset whose sum is 10?"*) into formal propositional satisfiability (pure existential QBF) CNF formulas, verifying reachability via dynamic programming.
* **Component Location:** [`qbf_engine/input_converter.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/qbf_engine/input_converter.py) (`NumericalConverter` class)
* **Applications & Software Used:**
  * **Python 3.10+ Regular Expressions (`re` module):** Argument parsing and regex extraction.
  * **Python Standard Library:** Sets, bitwise addition, list comprehension for combinatorial subset sum.

### 3.3. Structured Logic & LaTeX to QDIMACS Conversion Model
* **Purpose & Function:** Converts high-level formal logic expressions into standard QDIMACS format. Supports:
  * LaTeX mathematical notation (`\forall`, `\exists`, `\land`, `\lor`, `\neg`)
  * Unicode logic symbols (`∀`, `∃`, `∧`, `∨`, `¬`)
  * Unicode variable subscripts (`x₁`, `x₂`, `y₃` mapped to ASCII `x1`, `x2`, `y3`)
  * ASCII boolean operators (`forall`, `exists`, `AND`, `OR`, `NOT`)
  * Clause grouping, prefix extraction, and DIMACS 1-indexed variable mapping.
* **Component Location:** [`qbf_engine/input_converter.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/qbf_engine/input_converter.py) (`StructuredQBFConverter` class)
* **Applications & Software Used:**
  * **Python 3.10+ Standard Library:** `str.maketrans` (Unicode subscript to ASCII integer translation), `re` module (quantifier prefix parsing and matrix clause extraction), dictionary hash maps.

---

## 4. QBF Solvers & Formal Decision Procedure Models

### 4.1. Baseline Recursive Exhaustive Solver Model
* **Purpose & Function:** Built-in, pure-Python reference solver for testing, validation, and benchmarking. Implements recursive tree-search quantifier expansion:
  * Universal blocks ($\forall$): evaluates to TRUE if and only if **BOTH** branches hold.
  * Existential blocks ($\exists$): evaluates to TRUE if **AT LEAST ONE** branch holds.
  * Constrained by a safety limit of 30 variables.
* **Component Location:** [`solvers/baseline.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/solvers/baseline.py) (`BaselineSolverAdapter` class)
* **Applications & Software Used:**
  * **Python 3.10+ Standard Library:** Recursion, dictionary lookup for partial variable assignments, `time.perf_counter()` for high-resolution timing.
  * **`qbf_engine/parser.py`:** `QDIMACSParser`, `QBFFormula` AST.

### 4.2. DepQBF Solver Adapter Model
* **Purpose & Function:** Subprocess adapter wrapping the DepQBF solver, a search-based QCDCL solver featuring dependency learning and QDEP preprocessing.
* **Component Location:** [`solvers/depqbf.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/solvers/depqbf.py) (`DepQBFAdapter` class)
* **Applications & Software Used:**
  * **DepQBF (External C Executable):** Author: Florian Lonsing (http://lonsing.github.io/depqbf/).
  * **Python 3.10+ Standard Library:** `subprocess.run` (process isolation, stdin/stdout capturing, timeout enforcement), `shutil.which` & `os.path.isfile` (binary existence and availability detection), `tempfile.NamedTemporaryFile`, `time.perf_counter`.

### 4.3. CAQE Solver Adapter Model
* **Purpose & Function:** Subprocess adapter wrapping CAQE, a CDCL-based QBF solver with Counterexample-Guided Abstraction Refinement (CEGAR) and certificate synthesis.
* **Component Location:** [`solvers/external.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/solvers/external.py) (`CAQEAdapter` class)
* **Applications & Software Used:**
  * **CAQE (External C/C++ Executable):** React Group, Saarland University (https://www.react.uni-saarland.de/tools/caqe/).
  * **Python 3.10+ Standard Library:** `subprocess.run`, `tempfile`, `shutil`, `os`, `time.perf_counter`.

### 4.4. CADET Solver Adapter Model
* **Purpose & Function:** Subprocess adapter wrapping CADET, a specialized QBF solver optimized for 2QBF (one alternation: $\exists\forall$ or $\forall\exists$) using incremental determinization and Skolem function synthesis.
* **Component Location:** [`solvers/external.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/solvers/external.py) (`CADETAdapter` class)
* **Applications & Software Used:**
  * **CADET (External C/C++ Executable):** Author: Markus Rabe (https://github.com/MarkusRabe/cadet).
  * **Python 3.10+ Standard Library:** `subprocess.run`, `tempfile`, `shutil`, `os`, `time.perf_counter`.

---

## 5. Certificate & Formal Proof Verification Models

### 5.1. Certificate Generation Model
* **Purpose & Function:** Generates, structures, and stores formal proof certificates produced by solvers (Skolem functions for SAT instances, Herbrand functions for UNSAT instances, And-Inverter Graphs (AIG), resolution traces, and variable models).
* **Component Location:** [`backend/app/models/__init__.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/backend/app/models/__init__.py) (`Certificate` class) & [`backend/app/services/solve_service.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/backend/app/services/solve_service.py)
* **Applications & Software Used:**
  * **Python 3.10+ hashlib:** SHA-256 cryptographic checksum calculation for certificate integrity.
  * **Python uuid:** UUIDv4 unique certificate identification.
  * **PostgreSQL (v14+) & SQLAlchemy (v2.0.30):** Relational and inline text storage for proof artifacts.

### 5.2. Independent Certificate Verification Model
* **Purpose & Function:** Executes an independent validation of solver-generated certificates without trusting the solver's self-reported outcome. Applies the formal Decision Matrix:
  * Solver TRUE/FALSE + Certificate VALID $\rightarrow$ **ACCEPT**
  * Solver TRUE/FALSE + Certificate INVALID $\rightarrow$ **REJECT**
  * Solver TRUE/FALSE + Certificate MISSING $\rightarrow$ **UNVERIFIED**
  * Solver TRUE/FALSE + NOT_SUPPORTED $\rightarrow$ **UNVERIFIED**
  * Solver TIMEOUT / UNKNOWN $\rightarrow$ **UNKNOWN**
  * Solver ERROR $\rightarrow$ **ERROR**
* **Component Location:** [`backend/app/models/__init__.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/backend/app/models/__init__.py) (`CertificateVerification` class) & `solve_service.py`
* **Applications & Software Used:**
  * **Python 3.10+ Core Logic Engine**
  * **SQLAlchemy (v2.0.30) & PostgreSQL (v14+)**

---

## 6. Relational Database Models (16 SQLAlchemy ORM Entities)
All relational data models are implemented using **SQLAlchemy ORM (v2.0.30)** on top of a **PostgreSQL (v14+)** database, with migrations managed by **Alembic (v1.13.1)**.  
*Component Location:* [`backend/app/models/__init__.py`](file:///c:/Users/sachi/OneDrive/Documents/QBF/qbf-platform/backend/app/models/__init__.py)

1. **`User` Model (`users` table):** Handles user credentials, full name, active state, admin role, and timestamps. Applications: `passlib[bcrypt]` for password hashing, `python-jose` for JWT auth.
2. **`Problem` Model (`problems` table):** Stores raw user inputs, input types (`QDIMACS`, `STRUCTURED`, `NATURAL_LANGUAGE`, `NUMERICAL`, `EXAMPLE`), normalized outputs, and conversion notes.
3. **`QBFInstance` Model (`qbf_instances` table):** Canonical QDIMACS formula records, deduplicated globally by SHA-256 hash.
4. **`QBFFeatures` Model (`qbf_features` table):** 17-dimensional structural feature metrics extracted from the formula.
5. **`DifficultyPrediction` Model (`difficulty_predictions` table):** Predicted difficulty (`EASY`, `MEDIUM`, `HARD`), confidence, method, and explanation.
6. **`Solver` Model (`solvers` table):** Registered solver adapters, display names, versions, binary paths, and availability.
7. **`PortfolioDecision` Model (`portfolio_decisions` table):** Recommended solver, selection rationale, and ranked candidate scores.
8. **`SolverRun` Model (`solver_runs` table):** Full execution record, unique UUID, solver result, final decision, runtime (ms), memory (MB), stdout, stderr, exit code, and timeout status.
9. **`Certificate` Model (`certificates` table):** Certificate records, type (Skolem, Herbrand, AIG, trace), SHA-256, and content.
10. **`CertificateVerification` Model (`certificate_verifications` table):** Independent verification results, checker name, version, and runtime.
11. **`ExecutionStep` Model (`execution_steps` table):** Granular step-by-step pipeline execution tracking (`INPUT_RECEIVED`, `QBF_PARSED`, `QBF_VALIDATED`, `QBF_ANALYZED`, `DIFFICULTY_PREDICTED`, `SOLVER_SELECTED`, `SOLVER_EXECUTED`, `CERTIFICATE_GENERATED`, `CERTIFICATE_VERIFIED`, `FINAL_DECISION`).
12. **`MLModel` Model (`ml_models` table):** Registry of trained ML models, accuracy, precision, recall, F1, training samples, feature lists, and hyperparameter JSON configurations.
13. **`BenchmarkDataset` Model (`benchmark_datasets` table):** Benchmark dataset metadata (e.g. QBFEVAL, QBFLIB, user collections).
14. **`BenchmarkInstance` Model (`benchmark_instances` table):** Individual problem instances associated with benchmark datasets.
15. **`BenchmarkRun` Model (`benchmark_runs` table):** Historical benchmark execution metrics and random seeds.
16. **`AuditLog` Model (`audit_logs` table):** Security audit logs tracking user IDs, actions, resource types, IP addresses, and user agents.

---

## 7. Full-Stack Infrastructure & Application Software Stack

### 7.1. Backend Frameworks & Runtimes
* **Python 3.10+:** Primary server-side runtime for API, QBF engine, ML, and solver coordination.
* **FastAPI (v0.111.0):** High-performance asynchronous web framework providing RESTful API endpoints, automatic OpenAPI/Swagger documentation, and dependency injection.
* **Uvicorn (v0.30.1):** High-performance ASGI web server running FastAPI.
* **Pydantic (v2.7.1) & Pydantic-Settings (v2.3.0):** Data parsing, type validation, and environment configuration management.
* **SQLAlchemy (v2.0.30):** Object Relational Mapping (ORM) and connection pool management.
* **Alembic (v1.13.1):** Database schema migration management and revision tracking.
* **psycopg2-binary (v2.9.9) & pg8000 (v1.31.0):** PostgreSQL database connection drivers.
* **PostgreSQL 14+:** Enterprise relational database management system.
* **python-jose[cryptography] (v3.3.0):** Cryptographic JSON Web Token (JWT) encoding, decoding, and validation.
* **passlib[bcrypt] (v1.7.4):** Secure salted password hashing using the bcrypt algorithm.
* **python-multipart (v0.0.9):** Streaming multipart form data and file upload support.
* **httpx (v0.27.0):** Async HTTP client library.
* **aiofiles (v23.2.1):** Asynchronous filesystem operations.
* **python-dotenv (v1.0.1):** Environment variable configuration loader.
* **email-validator (>=2.0.0):** Email address syntax validation for user registration.
* **Redis (v5.0.4) & Celery (v5.4.0):** Distributed task queue and caching system architecture.
* **Pytest (v8.2.2) & Pytest-asyncio (v0.23.7):** Automated unit, integration, and asynchronous pipeline testing.

### 7.2. Frontend Frameworks & Libraries
* **Node.js (v18+) & NPM:** JavaScript runtime and package management.
* **React 18 (v18.3.1):** Component-based user interface library.
* **Vite (v5.4.8):** Next-generation frontend tooling and ultra-fast build bundler.
* **@vitejs/plugin-react (v4.3.1):** Fast Refresh and JSX transformation support for Vite.
* **React Router DOM (v6.26.2):** Single Page Application (SPA) client-side routing.
* **TanStack React Query (v5.56.2):** Server state management, asynchronous query caching, and synchronization.
* **Axios (v1.7.7):** Promise-based HTTP client for API communication with JWT interceptors.
* **Recharts (v2.12.7):** Composable SVG chart visualization library (runtime distributions, solver speedup comparisons, difficulty breakdowns).
* **Lucide React (v0.441.0):** Modern, clean icon set for interactive UI components.
* **Vanilla CSS (Custom Design System):** Modern dark-mode CSS architecture with glassmorphism, responsive flex/grid, and custom tokenized design variables.

### 7.3. Operating System, Automation & Development Tools
* **Windows PowerShell & Windows Command Shell (`cmd.exe`):** Automation scripts for one-click startup and background service execution:
  * `start_all.bat` / `start_all.ps1`: Starts backend and frontend simultaneously.
  * `start_backend.bat` / `start_backend.ps1`: Activates virtual environment and runs Uvicorn.
  * `start_frontend.bat` / `start_frontend.ps1`: Runs Vite development server.
  * `scripts/seed_database.py`: Database seeding script.
* **Git:** Distributed version control system.

---

## 8. Comprehensive Software & Library Version Matrix

| Software / Library | Version | Model / Subsystem |
| :--- | :--- | :--- |
| **Python** | $\ge$ 3.10 | Backend, Engine, ML, Solvers |
| **Node.js** | $\ge$ 18.0 | Frontend Runtime |
| **PostgreSQL** | $\ge$ 14.0 | Database & Provenance Storage |
| **FastAPI** | 0.111.0 | REST API Server |
| **Uvicorn** | 0.30.1 | ASGI Server |
| **Pydantic** | 2.7.1 | Data Validation & Schemas |
| **Pydantic-Settings** | 2.3.0 | Settings & Env Configuration |
| **SQLAlchemy** | 2.0.30 | ORM & Database Abstraction |
| **Alembic** | 1.13.1 | Database Migrations |
| **psycopg2-binary** | 2.9.9 | PostgreSQL Native Driver |
| **pg8000** | $\ge$ 1.31.0 | PostgreSQL Pure-Python Driver |
| **scikit-learn** | 1.5.0 | ML Difficulty Prediction Models |
| **NumPy** | 1.26.4 | Array & Feature Matrix Vectorization |
| **Pandas** | 2.2.2 | Data Manipulation & Analysis |
| **Joblib** | 1.4.2 | ML Model Serialization |
| **Python-Jose** | 3.3.0 | JWT Authentication & Cryptography |
| **Passlib (bcrypt)** | 1.7.4 | Password Security & Hashing |
| **python-multipart** | 0.0.9 | Form & File Upload Handling |
| **httpx** | 0.27.0 | Async HTTP Client |
| **aiofiles** | 23.2.1 | Asynchronous File I/O |
| **python-dotenv** | 1.0.1 | Environment Management |
| **email-validator** | $\ge$ 2.0.0 | Email Validation |
| **Redis** | 5.0.4 | Asynchronous Caching |
| **Celery** | 5.4.0 | Background Task Worker Queue |
| **Pytest** | 8.2.2 | Automated Testing Suite |
| **Pytest-asyncio** | 0.23.7 | Async Testing Engine |
| **AnyIO** | 4.4.0 | Asynchronous Concurrency |
| **React** | 18.3.1 | Frontend UI Library |
| **React DOM** | 18.3.1 | DOM Renderer |
| **Vite** | 5.4.8 | Frontend Build Tool |
| **@vitejs/plugin-react** | 4.3.1 | Vite React Plugin |
| **React Router DOM** | 6.26.2 | Client Routing |
| **TanStack React Query** | 5.56.2 | API State & Cache Management |
| **Axios** | 1.7.7 | HTTP API Client |
| **Recharts** | 2.12.7 | Data & Analytics Visualization |
| **Lucide React** | 0.441.0 | UI Icon System |
| **DepQBF** | Latest Binary | QCDCL Search Solver |
| **CAQE** | Latest Binary | CEGAR CDCL Solver |
| **CADET** | Latest Binary | 2QBF Determinization Solver |
