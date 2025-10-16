import joblib
import random
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

materials = ["copper", "cotton", "rubber", "steel", "lithium", "metal" , "nickel"]


def generate_lines(material, count=1000):
    lines = []
    labels = []
    bullish_templates = [
        f"{material.capitalize()} prices surged on strong demand.",
        f"{material.capitalize()} market bullish as production increases.",
        f"{material.capitalize()} demand rises, prices rebound.",
        f"Optimism for {material} due to new technology.",
        f"{material.capitalize()} surge led by supply tightness.",
        f"{material.capitalize()} market outlook positive, investor interest high."
    ]
    bearish_templates = [
        f"{material.capitalize()} prices fell amid oversupply.",
        f"{material.capitalize()} market bearish as demand drops.",
        f"{material.capitalize()} supply glut pushes prices lower.",
        f"Pessimism for {material} due to weak fundamentals.",
        f"{material.capitalize()} prices drop on global uncertainty.",
        f"{material.capitalize()} market outlook negative, selling pressure increases."
    ]
    for i in range(count // 2):
        template = random.choice(bullish_templates)
        lines.append(template)
        labels.append(1)  # Bullish

    for i in range(count // 2):
        template = random.choice(bearish_templates)
        lines.append(template)
        labels.append(0)  # Bearish

    return lines, labels


# Aggregate synthetic training dataset
all_lines = []
all_labels = []
for material in materials:
    lines, labels = generate_lines(material, 1000)
    all_lines.extend(lines)
    all_labels.extend(labels)

# Shuffle the dataset to prevent order bias
combined = list(zip(all_lines, all_labels))
random.shuffle(combined)
all_lines, all_labels = zip(*combined)

# Create and train the sentiment pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LogisticRegression(max_iter=200))
])
pipeline.fit(all_lines, all_labels)

# Save the model
joblib.dump(pipeline, 'sentiment_pipeline.joblib')
print("Model trained and saved as sentiment_pipeline.joblib")

# Sanity check: Make predictions on a few samples
test_samples = [
    "Cotton output is expected to rise this season.",
    "Rubber prices fall due to oversupply worries.",
    "Copper market is booming on higher demand.",
    "Global steel prices have plummeted amidst surplus.",
    "Lithium demand grows with EV market expansion.",
    "Weak cotton prices following reduced textile orders.",
    "Metal sector outlook remains strong this quarter."
]
preds = pipeline.predict(test_samples)
print("\nSample Test Predictions:")
for text, pred in zip(test_samples, preds):
    label = "Bullish" if pred == 1 else "Bearish"
    print(f"  \"{text}\" --> {label}")
