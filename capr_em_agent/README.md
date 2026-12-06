# CAPR-EM Agent

CAPR-EM is a computational research workflow for molecular design, property prediction and literature retrieval. It combines the CAPR candidate-prioritisation method with RNN, VAE and Transformer molecular generators, TabPFN property models and a local literature index. A language-model interface supports tool selection and task coordination. The computational modules and the language-model interface have separate roles: CAPR ranks candidates under specified constraints and preferences, while the interface handles user requests and calls the relevant tools.

## Repository structure

```text
capr/                     Task orchestration and tool interfaces
  agent.py                Reactive task controller
  planner.py              Planning and execution controller
  llm_client.py           OpenAI-compatible language-model client
  memory.py               Session and persistent memory
  reflection.py           Retry and query-revision policy
  journal.py              Background task records
  molecules.py            Molecule-name registry
  tools/                  Tool implementations and registry
capr_core/                Computational and retrieval modules
  literature_rag.py       Local full-text retrieval
  ml_predictor.py         Property-prediction interface
  agent_core.py           Molecular workflow and candidate ranking
  capr_core.py            CAPR preference scoring
  refs.py                 Reference and citation records
  web_search.py           Web-search interface
  property_extractor.py   Extraction of reported property values
  paths.py                Project paths
engines/
  generation_suite/       Molecular generators
  property_model/         TabPFN validation and model export
scripts/                  Initialisation and user interfaces
  templates/              Web interface templates
  static/vendor/          Local 3Dmol viewer library
config/                   Default configuration
data/                     Seed and reference datasets
literature/               Literature files and citation table
models/                   Model artefacts
outputs/                  Indices, task records and reports
tests/                    Offline unit tests
```

## Installation and configuration

Run commands from the repository root. The documented Python version is 3.12.

```bash
conda create -n capr_em_agent python=3.12 -y
conda activate capr_em_agent
python -m pip install -r requirements.txt
```

GPU use requires a PyTorch installation compatible with the local NVIDIA driver. `TABPFN_DEVICE` specifies the device used by TabPFN.

The language-model client uses an OpenAI-compatible interface. For the documented DeepSeek configuration, set the following environment variables in the shell used to launch the application.

Bash:

```bash
export DEEPSEEK_API_KEY=your_api_key
export LLM_BASE_URL=https://api.deepseek.com
export CAPR_MODEL=deepseek-chat
```

Windows PowerShell:

```powershell
$env:DEEPSEEK_API_KEY = "your_api_key"
$env:LLM_BASE_URL = "https://api.deepseek.com"
$env:CAPR_MODEL = "deepseek-chat"
```

Replace `your_api_key` with your own API key. Do not commit credentials to the repository. A locally hosted web interface does not imply that calls to an external language-model service are processed locally.

## Data and software components

### Literature collection

Place the full-text documents in `literature/papers/`. Supported file extensions are `.txt`, `.md`, `.markdown`, `.rst` and `.pdf`. PDF text is extracted with PyMuPDF. Scanned PDFs without a text layer require OCR before indexing.

The citation table is located at `literature/google_scholar_energetic_materials_2005_2018.csv`.

The literature index is prepared with `scripts/initialize.py` using the `literature` component. Its `--expected-literature` argument specifies the expected number of readable documents. This count depends on the local document collection, not simply the number of files in the directory. An existing index can be rebuilt using the documented `--force` option.

### Computational modules

The `engines/property_model/` directory contains the TabPFN validation and export pipeline. The molecular generator implementations are in `engines/generation_suite/`. CAPR scoring and its interface to the computational workflow are located in `capr_core/`.

The repository distinguishes model preparation from subsequent use of saved model artefacts. The initialisation scripts, model metadata and configuration files should be consulted when preparing a local installation. The software defaults should not be treated as the complete experimental protocol of the accompanying manuscript.

Use the asset-checking script to inspect a prepared installation:

```bash
python scripts/check_assets.py
```

## User interfaces

### Interactive console

```bash
python scripts/chat.py
```

The console retains the conversation context during a session. `/mode reactive` and `/mode planning` select the task controller; `/reset` clears the current context, and `/exit` closes the console.

The single-request command-line interface is provided by `scripts/run_agent.py`.

### Web interface

```bash
python scripts/web_chat.py
```

Open the address printed by the server. The documented default address is <http://127.0.0.1:5000>. The main workspace is available at `/console`. The host and port are configurable through `--host` and `--port`.

The browser interface provides conversation management, a system-status panel, task configuration and task-progress reporting. Conversation records are stored in SQLite. The execution panel displays available tool calls, tool outputs and task events; it is an execution record rather than independent evidence of scientific reasoning.

Molecular depictions use RDKit, and three-dimensional representations are displayed using the bundled 3Dmol viewer. These computational representations are not experimentally determined molecular or crystal structures.

## Task coordination

The reactive controller handles tool calls within a conversation. The planning controller supports tasks involving multiple steps and a bounded revision of the execution plan. The memory and retry modules maintain session information and handle unsuccessful tool calls. Longer computational tasks are managed through background task records.

The browser interface provides a confirmation step for task settings. Progress, returned results and available diagnostics can be inspected during execution. The cancellation control requests termination at a supported checkpoint rather than necessarily stopping an operation immediately.

CAPR is a candidate-prioritisation method. The presence of a language-model interface, task planning or automated tool execution does not establish unrestricted scientific autonomy.

## Tests

Run the offline unit-test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The suite covers the task controller, tool dispatch, error handling, molecule registry, retry policy and persistent memory. These tests address software behaviour and should not be interpreted as validation of scientific predictions or as an end-to-end assessment of externally hosted services.

## Reproducibility and scope

Property-model validation uses scaffold-held-out splits. Deployment bundles are subsequently exported using the curated datasets; their predictions are not a substitute for the held-out validation results. The posterior spread reported by the property-prediction interface is a Gaussian-equivalent quantity derived from model quantiles, not a calibrated standard deviation.

Predicted properties must be distinguished from previously reported measurements. Literature-derived values and computational outputs have different evidential status. Neither a molecular depiction nor a model prediction constitutes experimental characterisation.

The manuscript and its Supplementary Information describe the scientific methods and evaluation procedures. The software repository documents their computational implementation and the associated interfaces. Trained deployment bundles and generated results are not pre-populated in the source distribution described here.
