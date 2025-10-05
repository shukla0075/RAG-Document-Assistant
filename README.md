# 📄 Local RAG Document Q&A Assistant

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/downloads/release/python-311/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Local First](https://img.shields.io/badge/Privacy-100%25%20Local-brightgreen.svg)](https://en.wikipedia.org/wiki/Local-first_software)

A fully private, local web application that answers questions about your own documents using a powerful Retrieval-Augmented Generation (RAG) pipeline.

## 🚀 Why is This a Local-Only App?

This application is designed with **privacy as its core feature**. By running the entire AI pipeline—from document processing to answer generation—on your own machine, you can be 100% certain that your private data is never sent to the cloud or seen by any third party. This makes it ideal for working with sensitive personal or work-related documents.

![App Screenshot]
![Screenshot_1](screenshot1.png) ![Screenshot_2](screenshot2.png)
*(Instruction: Take a screenshot of your running Gradio app and save it, it will appear here.)*

## 📜 Project Overview

This project is a user-friendly web app built with Gradio that allows you to "chat" with your own files (PDFs and TXTs). It leverages the `Mistral-7B-Instruct` model running locally via `llama.cpp` to provide accurate, evidence-based answers sourced directly from your documents.

The project showcases a deep understanding of the RAG architecture, performance optimization for local AI models (especially on Apple Silicon), and the challenges of building stable, interactive AI applications.

## ✨ Features

-   **100% Private & Secure:** Your data never leaves your computer.
-   **Chat with your Files:** Supports uploading and querying multiple PDF and TXT documents at once.
-   **Optimized for Apple Silicon:** Leverages the M1/M2/M3 GPU via Metal for significantly accelerated performance.
-   **Evidence-Based Answers:** The RAG pipeline grounds the AI in your provided text, dramatically reducing hallucinations and incorrect information.
-   **Simple & Intuitive UI:** A clean, easy-to-use interface built with Gradio.

## 🛠️ Tech Stack

-   **Backend:** Python 3.11
-   **AI/ML Libraries:** LangChain, `llama-cpp-python`, `sentence-transformers`, ChromaDB
-   **Model:** `Mistral-7B-Instruct-v0.2` (GGUF format)
-   **Web Framework:** Gradio `4.29.0` (Stable)

## ⚙️ Setup and Installation

To run this project locally, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/shukla0075/rag-doc-assistant.git](https://github.com/shukla0075/rag-doc-assistant.git)
    cd rag-doc-assistant
    ```
2.  **Create and activate a virtual environment:**
    ```bash
    python3.11 -m venv venv
    source venv/bin/activate
    ```
3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    **Note for Apple Silicon:** For optimal performance, you may need to build `llama-cpp-python` with Metal support manually:
    ```bash
    CMAKE_ARGS="-DLLAMA_METAL=on" pip install --force-reinstall --no-cache-dir llama-cpp-python
    ```
4.  **Run the application:**
    ```bash
    python3.11 app.py
    ```
    Open the local URL provided in your browser.

## 🧠 The Journey & Key Learnings

This project was a practical deep dive into the real-world challenges of building performant and stable local AI applications. My journey involved several critical debugging and optimization stages:

1.  **Initial Prototype & Performance Issues:** The first version of the app was functional but extremely slow. A simple question about a one-page resume took over 11 minutes to answer. I diagnosed two initial bottlenecks: the large LLM was being reloaded into memory on every request, and the text embedding process was running on the CPU.

2.  **Optimization #1 - Caching & GPU Embeddings:** The first optimization was to refactor the code to load the LLM and embedding models only once at startup. I also modified the embedding process to use the M1's GPU (`'device': 'mps'`), which made document processing much faster.

3.  **Diagnosing the Inference Bottleneck:** While processing was faster, answer generation was still unacceptably slow. This isolated the problem to the LLM inference step itself. I learned that simply enabling the GPU was not enough; the workload had to be effectively transferred to it.

4.  **Breakthrough - GPU Offloading:** The key insight was the `n_gpu_layers` parameter in `LlamaCpp`. The initial value of `1` was offloading only a single model layer to the GPU. After research, I increased this to `35`, moving the vast majority of the model's computational weight to the GPU. This was the single most important change, reducing inference time from many minutes to under 30 seconds.

5.  **UI Stability & Versioning Hell:** With the backend optimized, I faced a series of frontend crashes (`TypeError`, `DuplicateBlockError`). This taught me a valuable lesson about the instability of rapidly developing libraries like Gradio. The fix was to abandon the high-level `gr.ChatInterface` wrapper and build a more robust UI manually using Gradio's fundamental `gr.Blocks` components, and pinning the library to a known stable version (`4.29.0`).

This iterative process underscored that for local AI, performance is not just about the model, but about deeply understanding the hardware, the software stack, and the importance of meticulous performance profiling.