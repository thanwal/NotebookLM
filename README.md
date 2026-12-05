# NotebookLM

**A Split Client-Cloud RAG and Process-Reward-Verified Study Assistant for Class 11–12 and JEE STEM Education**

Built as an LLM Course Project at the **Department of Artificial Intelligence & Data Engineering (AIDE), Malaviya National Institute of Technology (MNIT), Jaipur** (TRL 4).

## Overview

General-purpose LLMs frequently make silent algebraic or sign errors in multi-step Physics, Chemistry, and Mathematics (PCM) derivations, lack grounding in a student's own NCERT chapters or coaching notes, and cannot verify intermediate reasoning steps.

**NotebookLM** solves these issues at **zero API cost** by splitting the workload:

* **Local Client (Laptop CPU):** Keeps student notes private and local using Streamlit, persistent ChromaDB, and `BAAI/bge-small-en-v1.5` embeddings.

* **Cloud Inference Server (Kaggle Dual T4 GPUs):** Runs `Pix2Text` mixed prose-and-LaTeX OCR, 4-bit quantized `Qwen2.5-Math-7B-Instruct` generation (`cuda:0`), and `Qwen2.5-Math-PRM-7B` step-by-step auditing (`cuda:1`) over an unbuffered NDJSON Cloudflare Tunnel.

## Key Features

* **Local Multi-File RAG:** Upload NCERT PDFs (`PyMuPDF`) and coaching slides (`python-pptx`) into a persistent local ChromaDB store with idempotent `upsert` indexing.

* **Mixed English + LaTeX Screenshot OCR:** Attach cropped textbook problem screenshots directly in the bottom-pinned Streamlit chat bar; `Pix2Text` extracts both prose and inline equations with a fail-fast guard.

* **Real-Time Token Streaming:** Unbuffered NDJSON streaming (`/solve_stream`) eliminates Cloudflare HTTP 524 (100-second) gateway timeouts on long derivations.

* **Step-by-Step PRM Auditing:** Every completed derivation is split into steps, scored by `Qwen2.5-Math-PRM-7B` on `cuda:1` using `<extra_0>` separator logits, and flagged in the UI as **Correct** ($p_i > 0.8$) or **Flawed / Risk of Error** ($p_i \le 0.8$).

* **T4-Stable Quantized Inference:** Uses 4-bit NF4 double quantization with `torch.float32` compute, `attn_implementation="eager"`, and deterministic greedy decoding (`repetition_penalty=1.05`) to eliminate `fp16` activation overflow and multilingual logit collapse on Turing-architecture T4 GPUs.

## System Architecture

```
┌─────────────────────────────────────────┐
│        LOCAL CLIENT (Laptop CPU)        │
│  • Streamlit UI (app.py)                │
│  • PyMuPDF / python-pptx ingestion      │
│  • BAAI/bge-small-en-v1.5 + ChromaDB    │
└───────────────────┬─────────────────────┘
                    │ HTTPS + Unbuffered NDJSON
                    │ (Cloudflare Tunnel: trycloudflare.com)
┌───────────────────▼─────────────────────┐
│     CLOUD SERVER (Kaggle Dual T4)       │
│  • FastAPI: /health, /ocr, /solve_stream│
│  • Vision-OCR: Pix2Text (ONNX)          │
│  • cuda:0 → Qwen2.5-Math-7B-Instruct    │
│  • cuda:1 → Qwen2.5-Math-PRM-7B         │
└─────────────────────────────────────────┘

```

## Repository Structure

```
.
├── app.py                      # Local Streamlit frontend (streaming UI, LaTeX rendering, PRM audit panel)
├── rag_pipeline.py             # Local CPU RAG ingestion & ChromaDB retrieval (PDF/PPTX)
├── inference.ipynb             # Kaggle Dual T4 FastAPI backend + Cloudflare tunnel
├── requirements.txt            # Local laptop Python dependencies (CPU PyTorch)
├── pcm_jee_step_solver_lora/   # (Gitignored) Optional LoRA adapter weights
└── README.md

```

## Model Weights

The `pcm_jee_step_solver_lora/` directory (containing `adapter_model.safetensors`, \~154 MB) is excluded from this repository via `.gitignore` due to GitHub's 100 MB file size limit.

To run the project locally:

1. Download the LoRA adapter weights from \[insert Hugging Face / Google Drive link here\] *(or run the training script to generate them)*.

2. Place the `pcm_jee_step_solver_lora/` folder in the root directory of this repository.

## Setup & Usage

### 1. Cloud Backend Setup (Kaggle Dual T4)

1. Upload `inference.ipynb` to Kaggle.

2. In **Notebook Options**, enable **Accelerator: GPU T4 x2** and **Internet: ON**.

3. Run **Cell 1** to install dependencies and pin compatible OCR packages:

   ```bash
   !pip install -q -U "transformers==4.49.0" peft accelerate bitsandbytes fastapi uvicorn nest-asyncio python-multipart pix2text standard-imghdr
   !pip uninstall -y diffusers
   !pip install -q "cnstd==1.2.7.1" "cnocr==2.3.0.3" "rapidocr==3.2.0"
   !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
   !chmod +x /usr/local/bin/cloudflared
   ```

4. Click **Run → Restart Session** in Kaggle's top menu.

5. Skip Cell 1 and run **Cell 2** directly. Copy the printed `https://<random>.trycloudflare.com` Base URL.

### 2. Local Client Setup (Laptop)

1. Install local dependencies (uses lightweight CPU-only PyTorch wheels):

   ```bash
   pip install --default-timeout=300 -r requirements.txt
   ```

2. Paste your Kaggle Cloudflare Base URL into `KAGGLE_API_URL` in `app.py` (or enter it in the sidebar if configured).

3. Launch the Streamlit app:

   ```bash
   streamlit run app.py
   ```

4. Upload your Class 11–12 / JEE PDF or PPTX notes in the sidebar, type a question or attach a problem screenshot, and view the live-streamed derivation and PRM step audit.

## Team & Contributions

| Student Name | Roll No | Key Contributions |
| ----- | ----- | ----- |
| **Abhishek Meena** | `2023UAI1802` | Kaggle Dual-GPU FastAPI backend, 4-bit NF4 `float32` setup for Generator & PRM, unbuffered NDJSON streaming + Cloudflare tunnel, T4 `fp16` overflow & `Pix2Text` dependency fixes. |
| **Jaswant Arora** | `2023UAI1890` | Local Streamlit UI with live Markdown/LaTeX sanitization, CPU ChromaDB RAG pipeline (`bge-small-en-v1.5`), NCERT Class 12 Physics test suite, end-to-end validation & documentation. |

## References

1. P. Lewis *et al.*, "Retrieval-augmented generation for knowledge-intensive NLP tasks," *NeurIPS*, 2020.

2. H. Lightman *et al.*, "Let's verify step by step," *ICLR*, 2024 ([arXiv:2305.20050](https://arxiv.org/abs/2305.20050)).

3. A. Yang *et al.*, "Qwen2.5-Math technical report: Toward mathematical expert model via self-improvement," 2024 ([arXiv:2409.12122](https://arxiv.org/abs/2409.12122)).

4. T. Dettmers *et al.*, "QLoRA: Efficient finetuning of quantized LLMs," *NeurIPS*, 2023.

5. S. Xiao *et al.*, "C-Pack: Packed resources for general Chinese embeddings," *SIGIR*, 2024.