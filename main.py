# import os

# print("🚀 Training Model...")
# os.system("py src/train.py")

# print("\n✅ Training Completed!")
from src.predict import predict

print("✅ Model Loaded!")

while True:
    text = input("\nEnter tweet (or type 'exit' to stop): ")

    if text.lower() == "exit":
        print("👋 Program Ended")
        break

    print(predict(text))