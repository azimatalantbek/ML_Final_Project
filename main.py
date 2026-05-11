# ============================================================
# PROFESSIONAL TWITTER SENTIMENT ANALYSIS PROJECT
# Advanced Deep Learning Version
#
# Models:
# 1. Deep RNN
# 2. Deep Bidirectional LSTM
# 3. Deep GRU
#
# Advanced Features:
# - Bidirectional LSTM
# - Multiple Recurrent Layers
# - Batch Normalization
# - Dropout Regularization
# - EarlyStopping
# - ROC Curves
# - Confusion Matrices
# - WordCloud
# - Precision / Recall / F1 Graphs
# - Automatic Graph Saving
#
# ============================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

from wordcloud import WordCloud

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score
)

from sklearn.preprocessing import label_binarize

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Embedding,
    SimpleRNN,
    LSTM,
    GRU,
    Dense,
    Dropout,
    BatchNormalization,
    Bidirectional
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

from tensorflow.keras.utils import to_categorical

# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading Dataset...")

train_df = pd.read_csv(
    "twitter_training.csv",
    header=None
)

test_df = pd.read_csv(
    "twitter_validation.csv",
    header=None
)

train_df.columns = [
    "id",
    "entity",
    "sentiment",
    "text"
]

test_df.columns = [
    "id",
    "entity",
    "sentiment",
    "text"
]

train_df = train_df[["text", "sentiment"]]
test_df = test_df[["text", "sentiment"]]

train_df.dropna(inplace=True)
test_df.dropna(inplace=True)

print("Train Shape:", train_df.shape)
print("Test Shape:", test_df.shape)

# ============================================================
# DATASET DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

sns.countplot(x=train_df["sentiment"])

plt.title("Sentiment Distribution")

plt.savefig("sentiment_distribution.png")

plt.show()

# ============================================================
# TEXT CLEANING
# ============================================================

print("\nCleaning Text...")

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

train_df["text"] = train_df["text"].apply(clean_text)
test_df["text"] = test_df["text"].apply(clean_text)

# ============================================================
# WORD CLOUD
# ============================================================

print("\nGenerating WordCloud...")

all_words = " ".join(train_df["text"])

wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white"
).generate(all_words)

plt.figure(figsize=(12, 6))

plt.imshow(wordcloud)

plt.axis("off")

plt.title("Most Common Words")

plt.savefig("wordcloud.png")

plt.show()

# ============================================================
# TOKENIZATION
# ============================================================

MAX_WORDS = 10000
MAX_LEN = 120

print("\nTokenizing Text...")

tokenizer = Tokenizer(
    num_words=MAX_WORDS,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(train_df["text"])

X_train = tokenizer.texts_to_sequences(
    train_df["text"]
)

X_test = tokenizer.texts_to_sequences(
    test_df["text"]
)

X_train = pad_sequences(
    X_train,
    maxlen=MAX_LEN,
    padding='post'
)

X_test = pad_sequences(
    X_test,
    maxlen=MAX_LEN,
    padding='post'
)

# ============================================================
# LABEL ENCODING
# ============================================================

print("\nEncoding Labels...")

encoder = LabelEncoder()

y_train = encoder.fit_transform(
    train_df["sentiment"]
)

y_test = encoder.transform(
    test_df["sentiment"]
)

num_classes = len(np.unique(y_train))

y_train_cat = to_categorical(
    y_train,
    num_classes
)

y_test_cat = to_categorical(
    y_test,
    num_classes
)

print("Classes:", encoder.classes_)

# ============================================================
# CALLBACKS
# ============================================================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=2,
    verbose=1
)

# ============================================================
# MODEL FUNCTIONS
# ============================================================

# -------------------------
# RNN MODEL
# -------------------------

def build_rnn():

    model = Sequential()

    model.add(
        Embedding(
            MAX_WORDS,
            128,
            input_length=MAX_LEN
        )
    )

    model.add(
        SimpleRNN(
            128,
            return_sequences=True
        )
    )

    model.add(Dropout(0.4))

    model.add(
        SimpleRNN(64)
    )

    model.add(BatchNormalization())

    model.add(Dropout(0.4))

    model.add(Dense(64, activation='relu'))

    model.add(Dense(num_classes, activation='softmax'))

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

# -------------------------
# BIDIRECTIONAL LSTM MODEL
# -------------------------

def build_lstm():

    model = Sequential()

    model.add(
        Embedding(
            MAX_WORDS,
            128,
            input_length=MAX_LEN
        )
    )

    model.add(
        Bidirectional(
            LSTM(
                128,
                return_sequences=True
            )
        )
    )

    model.add(Dropout(0.4))

    model.add(
        Bidirectional(
            LSTM(64)
        )
    )

    model.add(BatchNormalization())

    model.add(Dropout(0.4))

    model.add(Dense(64, activation='relu'))

    model.add(Dense(num_classes, activation='softmax'))

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

# -------------------------
# GRU MODEL
# -------------------------

def build_gru():

    model = Sequential()

    model.add(
        Embedding(
            MAX_WORDS,
            128,
            input_length=MAX_LEN
        )
    )

    model.add(
        GRU(
            128,
            return_sequences=True
        )
    )

    model.add(Dropout(0.4))

    model.add(
        GRU(64)
    )

    model.add(BatchNormalization())

    model.add(Dropout(0.4))

    model.add(Dense(64, activation='relu'))

    model.add(Dense(num_classes, activation='softmax'))

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

# ============================================================
# CREATE MODELS
# ============================================================

models = {
    "RNN": build_rnn(),
    "LSTM": build_lstm(),
    "GRU": build_gru()
}

histories = {}
results = {}

# ============================================================
# TRAINING LOOP
# ============================================================

for name, model in models.items():

    print(f"\n========================")
    print(f"TRAINING {name}")
    print("========================")

    model.summary()

    history = model.fit(
        X_train,
        y_train_cat,
        epochs=20,
        batch_size=64,
        validation_split=0.2,
        callbacks=[
            early_stop,
            reduce_lr
        ]
    )

    histories[name] = history

    # =========================
    # PREDICTIONS
    # =========================

    predictions = model.predict(X_test)

    pred_classes = np.argmax(
        predictions,
        axis=1
    )

    # =========================
    # METRICS
    # =========================

    accuracy = accuracy_score(
        y_test,
        pred_classes
    )

    precision = precision_score(
        y_test,
        pred_classes,
        average='weighted'
    )

    recall = recall_score(
        y_test,
        pred_classes,
        average='weighted'
    )

    f1 = f1_score(
        y_test,
        pred_classes,
        average='weighted'
    )

    results[name] = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predictions": predictions,
        "pred_classes": pred_classes
    }

    # =========================
    # CLASSIFICATION REPORT
    # =========================

    print(f"\n{name} Classification Report\n")

    print(
        classification_report(
            y_test,
            pred_classes
        )
    )

# ============================================================
# RESULTS TABLE
# ============================================================

results_df = pd.DataFrame({

    "Model": list(results.keys()),

    "Accuracy": [
        results[m]["accuracy"]
        for m in results
    ],

    "Precision": [
        results[m]["precision"]
        for m in results
    ],

    "Recall": [
        results[m]["recall"]
        for m in results
    ],

    "F1-Score": [
        results[m]["f1"]
        for m in results
    ]
})

print("\n========================")
print("FINAL RESULTS")
print("========================")

print(results_df)

# ============================================================
# ACCURACY COMPARISON
# ============================================================

plt.figure(figsize=(8, 5))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"]
)

plt.title("Model Accuracy Comparison")

plt.ylabel("Accuracy")

plt.savefig("accuracy_comparison.png")

plt.show()

# ============================================================
# METRIC COMPARISON
# ============================================================

x = np.arange(len(results_df))

width = 0.25

plt.figure(figsize=(10, 6))

plt.bar(
    x - width,
    results_df["Precision"],
    width,
    label='Precision'
)

plt.bar(
    x,
    results_df["Recall"],
    width,
    label='Recall'
)

plt.bar(
    x + width,
    results_df["F1-Score"],
    width,
    label='F1-Score'
)

plt.xticks(
    x,
    results_df["Model"]
)

plt.legend()

plt.title("Precision / Recall / F1 Comparison")

plt.savefig("metric_comparison.png")

plt.show()

# ============================================================
# ACCURACY & LOSS GRAPHS
# ============================================================

for name, history in histories.items():

    # Accuracy
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history['accuracy'],
        label='Train Accuracy'
    )

    plt.plot(
        history.history['val_accuracy'],
        label='Validation Accuracy'
    )

    plt.title(f"{name} Accuracy")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.legend()

    plt.savefig(f"{name}_accuracy.png")

    plt.show()

    # Loss
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history['loss'],
        label='Train Loss'
    )

    plt.plot(
        history.history['val_loss'],
        label='Validation Loss'
    )

    plt.title(f"{name} Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()

    plt.savefig(f"{name}_loss.png")

    plt.show()

# ============================================================
# CONFUSION MATRICES
# ============================================================

for name in results:

    cm = confusion_matrix(
        y_test,
        results[name]["pred_classes"]
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title(f"{name} Confusion Matrix")

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig(
        f"{name}_confusion_matrix.png"
    )

    plt.show()

# ============================================================
# ROC CURVES
# ============================================================

print("\nGenerating ROC Curves...")

y_test_bin = label_binarize(
    y_test,
    classes=np.arange(num_classes)
)

for name in results:

    plt.figure(figsize=(8, 6))

    for i in range(num_classes):

        fpr, tpr, _ = roc_curve(
            y_test_bin[:, i],
            results[name]["predictions"][:, i]
        )

        auc_score = roc_auc_score(
            y_test_bin[:, i],
            results[name]["predictions"][:, i]
        )

        plt.plot(
            fpr,
            tpr,
            label=f"Class {i} AUC = {auc_score:.2f}"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle='--'
    )

    plt.title(f"{name} ROC Curve")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.legend()

    plt.savefig(f"{name}_roc_curve.png")

    plt.show()

# ============================================================
# BEST MODEL
# ============================================================

best_model = results_df.sort_values(
    by="Accuracy",
    ascending=False
).iloc[0]

print("\n========================")
print("BEST MODEL")
print("========================")

print(best_model)

# ============================================================
# FINAL CONCLUSION
# ============================================================

print("\n========================")
print("PROJECT COMPLETED")
print("========================")

print("""
Implemented Models:
- Deep RNN
- Bidirectional LSTM
- Deep GRU

Advanced Techniques:
- Dropout Regularization
- Batch Normalization
- EarlyStopping
- ReduceLROnPlateau
- Bidirectional Learning

Visualizations:
- WordCloud
- ROC Curves
- Confusion Matrices
- Accuracy/Loss Graphs
- Metric Comparison Graphs

Evaluation Metrics:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

All graphs automatically saved.
""")