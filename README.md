---
title: AuditMind
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
---

# AuditMind — AI-Powered Audit & Tax Assistant

A conversational RAG (Retrieval-Augmented Generation) agent for auditing documents. Upload PDFs, ask questions, and get cited answers grounded in your documents.

## Features

- **Layout-Aware PDF Chunking** — Extracts text, tables, and section headers with full formatting
- **Hybrid Search** — Combines vector similarity + keyword matching via Reciprocal Rank Fusion
- **Cross-Encoder Reranking** — BAAI/bge-reranker-base ensures the most relevant chunks surface
- **Grounded Synthesis** — Gemini 2.5 Flash generates answers with inline source citations
- **Semantic Cache** — Avoids redundant LLM calls for repeated/similar questions

## Tech Stack

- FastAPI + Gunicorn + Uvicorn
- BAAI/bge-small-en-v1.5 (local embeddings, no API needed)
- BAAI/bge-reranker-base (local cross-encoder reranker)
- Qdrant Cloud (vector database)
- Google Gemini 2.5 Flash (answer synthesis)
- LangGraph (agent orchestration)
