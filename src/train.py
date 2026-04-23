import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from preprocess import load_data
from dataset import TweetDataset

# Load data
df = load_data("data/tweets.csv")

# Split
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['text'].tolist(),
    df['suspicious'].tolist(),
    test_size=0.2,
    random_state=42
)

# Tokenizer
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

train_encodings = tokenizer(train_texts, truncation=True, padding=True)
test_encodings = tokenizer(test_texts, truncation=True, padding=True)

# Dataset
train_dataset = TweetDataset(train_encodings, train_labels)
test_dataset = TweetDataset(test_encodings, test_labels)

# Model
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)

# Training Arguments (optimized for your laptop)
training_args = TrainingArguments(
    output_dir='./models',
    num_train_epochs=1,   # 🔥 reduce heat
    per_device_train_batch_size=4,  # 🔥 reduce load
    per_device_eval_batch_size=4,
    logging_dir='./logs',
    save_strategy="epoch"
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

# Train
trainer.train()

# Save model
model.save_pretrained("models/")
tokenizer.save_pretrained("models/")