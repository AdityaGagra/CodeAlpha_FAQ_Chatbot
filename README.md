# CodeAlpha FAQ Chatbot (ATLAS AI)

An intelligent, rule-based Natural Language Processing (NLP) chatbot designed to answer frequently asked questions about a campus coding club. 

Unlike basic rule-based chatbots that rely on rigid if/else keyword matching, *ATLAS AI* features a custom, from-scratch implementation of an NLP preprocessing pipeline, a *TF-IDF (Term Frequency-Inverse Document Frequency) Vectorizer, and a **Cosine Similarity* engine built entirely in *vanilla JavaScript*.

LIVE DEMO : https://adityagagra.github.io/CodeAlpha_FAQ_Chatbot/FAQ_AI.html

## 🚀 Key Features

* *Custom NLP Preprocessing:* Tokenizes user input, normalizes case, strips punctuation via regex, and filters out common stopwords to extract semantic meaning.
* *Mathematical Vectorization:* Dynamically builds a corpus vocabulary and computes smoothed inverse document frequencies ($IDF$) across the dataset.
* *Cosine Similarity Matching:* Measures the angular distance between the user's vectorized query and the precomputed FAQ vector space to find the highest-scoring match.
* *Confidence Thresholding:* Implements a similarity fallback filter (0.15). If a query doesn't sufficiently match any known intent, the bot gracefully requests clarification.
* *Modern & Responsive UI:* Features a sleek, responsive chat card with a vibrant teal-to-purple linear gradient backdrop, styled message bubbles, and dynamic quick-reply suggestion chips.

---

## 📂 Project Structure

The project follows a clean, modular structure split across three fundamental web technologies:

```
CodeAlpha_FAQ_Chatbot/
│
├── FAQ_AI.html   # Main structure containing the chat interface layout and markup
├── style.css     # UI presentation layer with modern gradient styling and layouts
├── script.js     # The brain of the bot (Preprocessing, TF-IDF, and Similarity Engine)
├── LICENSE       # Project licensing permissions
└── README.md     # Project documentation
```
Internship Project Metadata
Organization: CodeAlpha
Developed by : Aditya Gagra ( Artificial Intelligence Intern )

Developer: Aditya (Artificial Intelligence Intern)

Status: Completed & Ready for Evaluation
