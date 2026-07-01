# Political Hoax Detection using BiLSTM and IndoBERT

Comparative analysis of Bidirectional Long Short-Term Memory (BiLSTM) and IndoBERT for Indonesian political hoax news detection.

---

## Features

- Comparative evaluation of BiLSTM and IndoBERT
- Indonesian text preprocessing pipeline
- Political hoax dataset construction
- Model evaluation using Accuracy, Precision, Recall, and F1-score

---

## Project Structure

```text
.
├── src/
├── results/
├── data/
├── notebooks/
├── requirements.txt
└── README.md
```

---

## Dataset

This repository does not include the original datasets because of repository size limitations and redistribution considerations.

The dataset was constructed from several publicly available Indonesian news and fact-checking sources.

| Source | Description |
|--------|-------------|
| CNN Indonesia | Legitimate Indonesian news articles |
| Kompas.com | Legitimate Indonesian news articles |
| Tempo.co | Legitimate Indonesian news articles |
| TurnBackHoax | Indonesian hoax and fact-checking dataset |

### Dataset Preparation Pipeline

1. Collect legitimate news from CNN Indonesia, Kompas, and Tempo.
2. Collect hoax articles from TurnBackHoax.
3. Filter political-related articles.
4. Clean and normalize text.
5. Remove duplicates.
6. Build balanced dataset.
7. Split into training and testing sets.

---

## Reproducing the Dataset

Run the preprocessing pipeline sequentially:

```bash
python src/data_preparation.py
python src/filter_political_hoax.py
python src/build_dataset.py
python src/preprocessing_bilstm.py
python src/preprocessing_indobert.py
```

---

## Installation

```bash
git clone https://github.com/USERNAME/hoax-politik-bilstm-indobert.git

cd hoax-politik-bilstm-indobert

pip install -r requirements.txt
```

---

## Training

### BiLSTM

```bash
python src/train_bilstm.py
```

### IndoBERT

```bash
python src/train_indobert.py
```

---

## Evaluation

```bash
python src/evaluation.py
```

Evaluation results are available in:

```
results/
```

---

## Results

The repository includes:

- Classification Report
- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1-score

---

## Technologies

- Python
- TensorFlow
- Transformers
- IndoBERT
- Pandas
- NumPy
- Scikit-learn
- NLTK

---

## License

MIT License