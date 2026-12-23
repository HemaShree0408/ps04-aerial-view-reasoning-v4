# PS-04 Aerial View Image Reasoning (v4)

Answers questions about a before / after satellite image pair of a disaster area, with the answer as
`{"id", "answer", "region"}` JSON, a short summary and an evidence image.

**Pipeline:** upload → image check (satellite metadata, else Qwen3.5-2B) → question parsed by template
rules or Qwen3.5-2B, which also picks the tool → tool call:
- `segment`: teammate-trained Mask2Former finds every building (plain building counts)
- `segment_and_classify`: Mask2Former, then the team's Siamese U-Net grades damage (damage questions)

→ deterministic reasoning → JSON answer + evidence image + Qwen3.5-2B summary.
All models run locally; no API key is needed.

## Setup

1. Python packages: `pip install -r requirements.txt`
2. Model weights: get the zip from Teams and place the files as described in `models/README.md`.
3. VLM: install [Ollama](https://ollama.com), then `ollama pull qwen3.5:2b-q8_0` (keep Ollama running).
4. Optional, for the practice gallery and benchmark: put the dataset folder `CIT_Hackathon_PS04_aerial/` in the project root.

## Run the web app

```
uvicorn backend.api:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000: choose a practice pair or upload a before / after pair, then ask a question.

## Write answers.jsonl for a question set

```
python run_benchmark.py                                   # practice set, scored against its key
python run_benchmark.py --data <test folder> --out outputs/answers.jsonl
python run_benchmark.py --no-vlm                          # template questions only, no VLM calls
```
The test folder must look like the practice folder: `questions.jsonl` plus the images it lists.

## Settings (environment variables)

| Variable | Default | Meaning |
| - | - | - |
| `OLLAMA_MODEL` | `qwen3.5:2b-q8_0` | Qwen3.5-2B build in Ollama |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server |
| `VLM_RUNTIME` | `ollama` | `ollama`, or `transformers` (16-bit Hugging Face model) |
| `M2F_SIZE` | 1024 | Mask2Former input size |
| `M2F_THRESHOLD` | 0.5 | Minimum confidence for a building |
| `GUARDRAIL_MODE` | `warn` | `strict`, `warn` or `off` for the image check |
| `DEVICE` | auto | `cuda` or `cpu` |

## Code

| File | Role |
| - | - |
| `backend/api.py` | FastAPI server and web routes |
| `backend/pipeline.py` | Image check, question → tool call → answer → summary |
| `backend/tools.py` | The two tools: `segment`, `segment_and_classify` |
| `backend/metadata_check.py` | Satellite metadata check (skips the VLM when present) |
| `backend/vlm.py`, `backend/local_vlm.py` | Qwen3.5-2B prompts and Ollama / Transformers calls |
| `backend/query_parser.py` | Template rules, schema validation, tool selection |
| `backend/segmentation.py` | Mask2Former building instances |
| `backend/damage.py` | Siamese U-Net damage grading |
| `backend/geometry.py`, `backend/scene.py` | Centroids, quadrants / halves, cached scene JSON |
| `backend/reasoning.py` | Counting, comparisons, "cannot be determined" rules |
| `backend/visualize.py` | Evidence image |
| `backend/labels.py` | Reading dataset label files |
| `frontend/index.html` | Web UI |
| `run_benchmark.py` | `questions.jsonl` → `answers.jsonl` |
