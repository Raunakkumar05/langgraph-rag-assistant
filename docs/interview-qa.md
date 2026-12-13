# Interview Q&A — LangGraph RAG Assistant

Answers written the way you should *say* them out loud: short, concrete, and tied
to your own code. Point at file names when you answer — it proves you built it.

---

## 1. "Tell me about this project."

> "It's a document Q&A assistant built with LangGraph. You upload PDFs or notes, and it
> chunks and embeds them into ChromaDB. When you ask a question, a LangGraph state graph
> retrieves the most similar chunks, grades whether they're actually relevant, generates
> an answer strictly from that context, and then runs two self-checks — one for
> hallucination, one for whether the answer actually addresses the question. If either
> check fails it regenerates, up to two attempts. I built it because plain RAG silently
> returns garbage when retrieval fails, and I wanted the system to detect that."

---

## 2. "Why LangGraph? Why not just LangChain's RetrievalQA chain?"

> "A chain is linear: retrieve → generate → done. But my flow isn't linear. Depending on
> the retrieval quality I need to branch, loop back, and retry. LangGraph models exactly
> that: nodes are functions over a shared state, and conditional edges decide what runs
> next. With a chain I'd have to write all that control flow by hand outside the
> framework. LangGraph also gives me the execution trace for free, which I show in the UI."

---

## 3. "Explain the graph."

```
START → retrieve → grade_documents ─┬─ relevant ──────────────────→ generate
                                     └─ not relevant → web_search ──┘

generate ─┬─ has context → check_hallucination ─┬─ grounded ──→ check_answer ─┬─ useful → END
          │                                     └─ not grounded → generate   └─ not useful → generate
          └─ no context ───────────────────────────────────────────────────→ check_answer
```

> "`retrieve` pulls four chunks from Chroma. `grade_documents` asks the LLM, per chunk,
> 'is this relevant to the question?'. If nothing survives, we route to `web_search`
> instead of generating from junk. `generate` answers using only the surviving context.
> If web search is unavailable or empty too, it switches to a general-knowledge prompt
> and labels the answer clearly. `check_hallucination` asks whether every claim is
> supported by that context, and `check_answer` asks whether the answer is useful. Both
> can send us back to `generate`, guarded by an attempt counter so it can't loop forever.
> General-knowledge answers skip `check_hallucination` because there's no context to
> verify against."

---

## 4. "How does the state work? Why TypedDict?"

> "`GraphState` in `src/state.py` is a TypedDict holding the question, retrieved docs,
> the answer, the three grades, an attempts counter, and a step log. Each node takes the
> full state and returns *only the keys it changed*; LangGraph merges the update in. I used
> TypedDict instead of a Pydantic model because it's the documented LangGraph pattern and
> it's cheap — no validation cost per node. Pydantic would make sense if I needed runtime
> schema validation on inputs."

---

## 5. "What is the chunk size and why?"

> "1000 characters with 200 overlap, using RecursiveCharacterTextSplitter, in
> `src/document_loader.py`. 1000 is large enough to hold a complete idea but small enough
> that an embedding stays focused on one topic. The 200-character overlap means a sentence
> that straddles a boundary still appears whole in one of the chunks. I split on paragraph,
> then newline, then sentence, then word — so it degrades gracefully instead of cutting mid-word."

---

## 6. "Why ChromaDB?"

> "It's embedded and persistent — a local folder, no server to run — which is right for a
> portfolio project. It also plugs directly into LangChain's `VectorStore` interface, so
> swapping to pgvector or Pinecone later is a one-file change: `src/vector_store.py` is the
> only file that knows Chroma exists."

---

## 7. "How do you prevent hallucination?"

Three layers — name all three:

> "First, the generation prompt is locked to the retrieved context, and it's instructed to
> say 'I don't have enough information' rather than guess. Second, `check_hallucination`
> independently asks the LLM whether the answer is supported by the context — a separate
> call, so it's a real check, not the generator grading its own homework in the same
> prompt. Third, if it fails, the retry prompt adds an explicit instruction that a previous
> answer contained unsupported claims. It's capped at two attempts so cost stays bounded.
> And if nothing relevant is retrieved at all, the general-knowledge fallback is explicitly
> labelled, so an ungrounded answer is never presented as if it came from the documents."

---

## 8. "What happens if the documents don't contain the answer?"

> "That's the Corrective RAG path. `grade_documents` marks everything irrelevant, so we
> route to `web_search`. If a Tavily key is configured we search the web and generate from
> those results. If not, or the search comes back empty, `generate` uses a separate
> general-knowledge prompt instead of refusing: the answer is prefixed with 'General
> knowledge — not found in your indexed documents', and the state records
> `answer_source = 'general_knowledge'`. The graph then routes straight to `check_answer`
> and skips `check_hallucination`, because there is no retrieved context to ground
> against. If the chunks were relevant but simply don't contain the answer, the grounded
> prompt still returns an honest refusal. Either way the user can see exactly which path
> ran in the step trace."

---

## 9. "How do you keep it from looping forever?"

> "`max_generation_attempts` in `config.py` is 2. `generate` increments `attempts`, and both
> routing functions check it before sending work back to `generate` — once the cap is
> reached they fall through to `check_answer` or `END`. I also have an explicit test,
> `test_hallucination_triggers_exactly_one_regeneration`, that asserts the LLM is called
> exactly twice, so a regression that reintroduces an infinite loop fails CI."

---

## 10. "How did you test something that calls an LLM?"

> "Two levels. Unit tests cover the pure stuff — chunking and the heuristic relevance
> checker — with no LLM at all. For the graph, I inject a `FakeLLM` whose yes/no answers
> are driven by flags I set per test. That lets me assert on *routing*: irrelevant docs
> produce a web-search step, no context produces a labelled general-knowledge answer that
> skips the groundedness check, a failed hallucination check produces exactly one retry,
> and the retry prompt contains the stricter warning. All 18 tests run offline in under a
> second, which is why this is safe to put in CI."

---

## 11. "What would you improve?"

Pick two and be specific — vague answers are worse than none:

> "**Reranking.** Right now I take the top 4 by vector similarity. A cross-encoder reranker
> over the top 20 would improve precision noticeably. **Evaluation.** I'd add RAGAS
> faithfulness and answer-relevancy scoring so I could measure whether a prompt change
> actually helped, instead of eyeballing it. Beyond that: a `MemorySaver` checkpointer for
> multi-turn conversation, and hybrid BM25 + vector search for keyword-heavy questions."

---

## 12. "What was the hardest bug?"

> "Metadata. LangChain's loaders put the *full absolute path* in `metadata['source']`, so my
> UI was citing `C:\Users\...\data\documents\guide.pdf` instead of `guide.pdf`. I'd used
> `setdefault`, which never fires because the key already exists. Switching to explicit
> assignment fixed it — a good reminder that `setdefault` only helps when the key is absent."

---

## 13. "How would this scale?"

> "Three separate bottlenecks. **Ingestion** is embarrassingly parallel — batch the
> embedding calls and it's a throughput problem, not a design problem. **Retrieval** is the
> real one: at millions of chunks I'd move off local Chroma to a managed vector DB with
> proper indexing. **LLM cost** is where the current design hurts most — I make up to five
> LLM calls per question (grade each doc, generate, two checks). I'd batch the document
> grading into a single structured-output call, and skip the checks entirely when retrieval
> confidence is very high."

---

## Quick facts to memorise

| Question | Your answer |
|---|---|
| Chunk size / overlap | 1000 / 200 characters |
| Retrieval depth | top 4 chunks |
| Max regeneration attempts | 2 |
| Graph nodes | 6 |
| Number of conditional edges | 4 |
| Vector DB | ChromaDB, persisted to `chroma_db/` |
| LLM providers | Groq `openai/gpt-oss-120b`, OpenAI `gpt-4o-mini`, or Ollama `llama3.2` |
| Embedding providers | local ONNX MiniLM (free), OpenAI, or Ollama |
| Tests | 18, all offline |
