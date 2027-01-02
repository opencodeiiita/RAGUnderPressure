\# Task 06: Dense Retrieval vs TF-IDF



\## 1. Objective



This task compares semantic dense retrieval with a traditional TF-IDF

retrieval baseline using the same NCERT Biology passage corpus and

benchmark questions.



The objective is to evaluate how effectively each method retrieves

relevant textbook pages.



\## 2. Dataset



\- Corpus: NCERT Biology Class 11 and Class 12

\- Source documents: 32 PDFs

\- Extracted pages/passages: 480

\- Benchmark questions: 60

\- Answerable questions evaluated: 50

\- Unanswerable questions excluded: 10

\- Benchmark version: v1



Both retrieval methods use the same extracted passage file.



\## 3. Retrieval Methods



\### Dense Retrieval



Model: `sentence-transformers/all-MiniLM-L6-v2`



1\. Encode each passage into a dense vector.

2\. Encode each question into a dense vector.

3\. Normalize the embeddings.

4\. Calculate cosine similarity using vector dot products.

5\. Rank passages by similarity and return the top 10.



Implementation: `src/rag\_under\_pressure/retrieval/dense.py`



\### TF-IDF Retrieval



Library: `scikit-learn`



1\. Fit a TF-IDF vectorizer on the passage texts.

2\. Transform the questions using the same vocabulary.

3\. Calculate cosine similarity between question and passage vectors.

4\. Rank passages and return the top 10.



Implementation: `src/rag\_under\_pressure/retrieval/tfidf.py`



\## 4. Evaluation Results



| Metric | Dense | TF-IDF | Better |

|---|---:|---:|---|

| Page Recall@1 | 0.6033 | 0.5883 | Dense |

| Page Recall@3 | 0.8033 | 0.7700 | Dense |

| Page Recall@5 | 0.8500 | 0.8617 | TF-IDF |

| Page Recall@10 | 0.9500 | 0.9383 | Dense |



Dense retrieval performs better at Recall@1, Recall@3 and Recall@10.

TF-IDF performs slightly better at Recall@5.



Neither method consistently outperforms the other at every cutoff.



\## 5. Question-Level Observations



\### Dense retrieval win: Q005



Question: Which immunoglobulin type is associated with the allergic

response described in the textbook?



Dense retrieval ranked the relevant page containing the IgE explanation

first. TF-IDF ranked a more general immunity page first and the relevant

allergy page second.



\### TF-IDF retrieval win: Q011



Question: What are the chemical messengers secreted by endocrine glands

called, and how do they reach distant target organs?



TF-IDF ranked the page containing the direct definition and blood

transport explanation first. Dense retrieval ranked another page first.



These examples show that semantic similarity and lexical matching can

retrieve different evidence for the same question.



\## 6. Fair Comparison



\- Both methods use the same 480 passages.

\- Both methods use the same 60 benchmark questions.

\- Both return up to 10 ranked passage IDs per question.

\- Only question text is used for retrieval.

\- Benchmark qrels and metadata are used only during evaluation.

\- No hybrid retrieval, reranking or query rewriting is used.



\## 7. Dependencies



Install the project and Task 06 dependencies:



```powershell

python -m pip install -r starter/requirements.txt

python -m pip install -r requirements-task06.txt

