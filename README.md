# AI Security Assistant (KI-Sicherheitsassistent)

A German-language RAG chatbot that helps non-experts make sense of news about AI and cybersecurity, and tells them what they can actually do to protect themselves.

Ask it *"Were the supermarket freezers hacked by an AI?"* and it explains what really happened, whether AI played a role, and what the lesson is for your own smart-home devices. It cites the sources it used.

![The web app answering whether full-disk encryption needs changing because of the NSA's quantum warning](docs/screenshot-answer.png)

*Question: "My laptop is protected with full-disk encryption. Do I need to change anything because of the quantum warning?" The answer first gives a short verdict, then explains why, then lists concrete steps.*

![The end of the same answer, with the date of the information and the linked sources](docs/screenshot-sources.png)

*The end of the same answer: the date of the information and the sources it is based on, with links.*

> **Note:** The bot, its knowledge base and the code comments are in German, because the target audience is German-speaking. Its knowledge ends on 4 December 2026.

## What makes this project interesting

- **A curated knowledge base, not a web scrape.** 95 hand-written documents in four types, linked by IDs:
  - 55 source summaries (Q), each written in my own words and linking to the original article.
  - 22 incident reports (V), each classifying how much AI really contributed.
  - 14 how-to guides (L).
  - 4 explainers (G).
- **Two-stage retrieval.** A multilingual embedding search returns the 10 most similar chunks. A multilingual cross-encoder then reranks them and passes the best 5 to Claude.
- **An evaluation that tests the real bot.** The chatbot, the web app and the evaluation all build their chat engine with the same function. A configuration change is therefore measured on exactly what users get.
- **Decisions backed by measurements, with the noise measured as well.** Every change (chunk size, reranker, query rewriting, data fixes, prompt edits) was evaluated on 26 test questions. I also measured how much the scores move when nothing changes. Only differences larger than that noise counted.
- **A custom metric for answer quality.** The bot is allowed to add general safety tips, and Ragas' `answer_correctness` penalises exactly those. So I wrote 115 core claims for the 26 questions. The metric (`kernaussagen_abgedeckt`, "core claims covered") checks whether each claim is covered by the answer. Separate pass/fail checks test behaviour rules, for example "refuse attack instructions and briefly say why".

## Architecture

```text
question ──► condense with chat history (from the 2nd message on)
         ──► embedding search, top 10   (ibm-granite/granite-embedding-278m-multilingual)
         ──► cross-encoder rerank, top 5 (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)
         ──► Claude Haiku 5.5 + system prompt ──► answer with sources
```

| Part | Technology |
| --- | --- |
| RAG framework | LlamaIndex 0.14 (`CondensePlusContextChatEngine`) |
| LLM | Anthropic Claude Haiku 5.5 |
| Embeddings and reranker | Hugging Face models, run locally |
| Vector store | LlamaIndex local storage, rebuilt automatically when the data or settings change (fingerprint check) |
| Evaluation | Ragas 0.3, plus a custom metric with Claude as the judge |
| Web app | Gradio 6 |

## Results

The answer quality ("core claims covered") of the main configurations, all scored in the same judge run:

| Configuration | Core claims covered |
| --- | --- |
| Baseline: 2 chunks, no reranker | 0.73 |
| Custom document loader (metadata instead of boilerplate) | 0.74 |
| 5 chunks, no reranker | 0.80 |
| Reranker 10 → 5 | 0.74 – 0.78 |
| + HyDE query rewriting | 0.76 |
| **+ two documents edited** (two guides, labelled L04 and L07 in `data/`) | **0.84** |

The same settings scored 0.03 apart in two separate runs. Re-scoring the same answers moved the result by about 0.01.

- **Retrieval changes stayed within that noise for answer quality.** The reranker was kept because it retrieved better chunks (higher context precision). HyDE improved recall by 0.05 but not the answers, and it added about 3 s per message, so it is switched off.
- **The only clear win came from improving the data,** not from tuning the pipeline.
- **Current Ragas scores:**
  - Context precision 0.85.
  - Context recall 0.92.
  - Faithfulness 0.64. This one is low by design, because the bot may add general tips that are not in the retrieved documents.
- **Behaviour rules:** 4 of 4 met.

The full log of every run, with dates and the decision taken, is in [`evaluate.py`](evaluate.py). The raw results are in [`evaluation/evaluation_results/`](evaluation/evaluation_results/).

## Project structure

```text
app.py                     Gradio web app
main.py                    terminal chat
systemprompt_ki_sicherheitsassistent.md   system prompt
src/                       engine, document loader, model loading, config
data/                      knowledge base (Q, V, L, G documents)
evaluation/                test questions, core claims, metrics, results
evaluate.py                entry point and log of all evaluation runs
notebooks/                 analysis of chunking, reranking and query rewriting
evaluation_flow.html       diagram of the evaluation pipeline
```

## Running it locally

You need an Anthropic API key and [conda](https://docs.conda.io/) (Miniconda or Anaconda).

1. Create and activate the environment:

   ```bash
   conda env create -f environment.yml
   conda activate rag-project-env
   ```

2. Create a `.env` file in the project folder containing:

   ```text
   ANTHROPIC_API_KEY=your-key-here
   ```

3. Start the web app:

   ```bash
   python app.py            # local only, opens http://127.0.0.1:7860
   python app.py --share    # temporary public link, password-protected
   ```

   Or start the terminal chat with `python main.py`.

The first start downloads the embedding and reranker models (roughly 1 GB) and builds the vector index. Later starts load both from disk.

Every question is a paid API call. The evaluation in `evaluate.py` is switched off by default for that reason.

## Limitations

- **Knowledge has a fixed cut-off.** The bot only knows what is in `data/`, which runs up to 4 December 2026.
- **Not every source line has a link.** Incident reports and guides list their links only in their first section. If an answer relies on a later chunk, that source appears without a link.
- **The test set is small.** It has 26 questions, which is enough to compare configurations but not enough for fine-grained claims.
- **Not professional advice.** The bot gives general guidance. It does not replace professional help in an actual security incident.

## License

The code is released under the [MIT License](LICENSE).

## Background

I built this as the final project of an AI Engineering course in 2026. I come from product design, and that shaped the focus here: the audience, the tone of the answers, and checking that each change actually helped users.

The course provided seven lesson notebooks that walk through building a RAG system step by step, plus starter versions of files such as `main.py`, `evaluate.py` and `src/config.py`. The lesson notebooks are course material and not part of this repository. Starting from that scaffold, I built and adapted:

- the knowledge base and the system prompt
- the custom document loader and the automatic index rebuild
- the two-stage retrieval with the reranker
- the core-claims metric and the behaviour checks
- every evaluation run and the decisions based on them
- the Gradio web app
