import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# Load saved model
model = DistilBertForSequenceClassification.from_pretrained("models/")
tokenizer = DistilBertTokenizer.from_pretrained("models/")

def predict(text):
    text_lower = text.lower()

    # 🧠 NEGATION LOGIC (ADD HERE)
    negations = ["not", "don't", "won't", "never", "no"]
    danger_words = ["kill", "hurt", "hate"]

    if any(n in text_lower for n in negations) and any(d in text_lower for d in danger_words):
        return "✅ Safe (Negation detected)"

    # 🤖 MODEL PREDICTION
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    pred = torch.argmax(probs).item()

    return "⚠️ Suspicious" if pred == 1 else "✅ Safe"