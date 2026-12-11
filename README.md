# Suspicious Tweet Detection Using DistilBERT

## Project Overview

Suspicious Tweet Detection is an NLP-based text classification project that identifies whether a given tweet contains suspicious or potentially harmful content.

The project uses **DistilBERT**, a lightweight Transformer-based language model, to understand tweet text and classify it into two categories: Suspicious and Safe.

The model is trained using a labeled tweet dataset and can make predictions on new user-provided text.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Pandas
- Scikit-learn
- Natural Language Processing (NLP)

## Features

- Detects suspicious content in tweets.
- Uses DistilBERT for text classification.
- Performs text tokenization using DistilBERT Tokenizer.
- Uses a trained model to predict new tweet inputs.
- Includes basic negation handling for selected danger-related words.
- Supports interactive predictions through the command line.

## Project Structure

```text
SuspiciousTweetDetection/
│
├── data/
│   └── tweets.csv
│
├── models/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer_config.json
│   └── vocab.txt
│
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── preprocess.py
│   └── dataset.py
│
├── main.py
└── README.md
```

## Model Description

This project uses DistilBERT, a smaller and faster version of BERT, for sequence classification.

The model follows these steps:

1. **Input Text:** A tweet is provided by the user.
2. **Tokenization:** The DistilBERT tokenizer converts text into tokens.
3. **Encoding:** Tokens are converted into numerical representations.
4. **Classification:** The trained DistilBERT model processes the input.
5. **Prediction:** The model classifies the tweet as Suspicious or Safe.

## Dataset

The project uses a labeled CSV dataset containing tweet text and corresponding suspicious labels.

| Column | Description |
|---|---|
| text | Tweet content |
| suspicious | Classification label |

## Installation

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Navigate to the project directory**

```bash
cd SuspiciousTweetDetection
```

**3. Install the required libraries**

```bash
pip install torch transformers pandas scikit-learn
```

## How to Run

**Step 1: Train the model**

```bash
python src/train.py
```

The trained model and tokenizer will be saved in the `models/` directory.

**Step 2: Run the prediction program**

```bash
python main.py
```

**Step 3: Enter a tweet**

Example:

```text
Enter tweet: I will never hurt anyone
```

The program displays the prediction:

```text
Safe
```

Type `exit` to stop the program.

## Technologies and Concepts Learned

- Natural Language Processing
- Transformer Architecture
- DistilBERT
- Text Classification
- Model Training and Evaluation
- Tokenization
- Python-based AI/ML Development

## Future Enhancements

- Improve classification accuracy with additional training data.
- Develop a web-based user interface.
- Integrate the model with a REST API.
- Explore advanced NLP techniques for better contextual understanding.

## Author

**Keerthana Gopu**

B.E. Computer Science and Engineering  
Kongu Engineering College

**GitHub:** https://github.com/KEERTHANA-GOPU07

---

*This project was developed as part of my learning journey in Artificial Intelligence, Machine Learning, and Natural Language Processing.*
