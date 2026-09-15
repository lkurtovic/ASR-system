# pip install librosa hmmlearn numpy scipy
#
# Pretpostavlja da je "dataset/" već organiziran (npr. preko preimenuj_snimke.py)
# kao:
#   dataset/upali_svjetlo/train1.wav ... train7.wav, test1.wav ... test3.wav
#   dataset/ugasi_svjetlo/...
#   ...
#
# Pokreni jednostavno: python treniraj_recenice.py

import os
import sys
import numpy as np
import librosa
from hmmlearn import hmm

DATASET_PATH = "dataset"
STATES_PER_WORD = 5


# ==========================================================
# 1. Akustične značajke (MFCC)
# ==========================================================

def extract_mfcc(file_path):
    y, sr = librosa.load(file_path, sr=16000)
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13,
        n_fft=400,
        hop_length=160
    )
    return mfcc.T


# ==========================================================
# 2. Učitavanje trening podataka
# ==========================================================

def load_training_data(dataset_path):
    data = {}
    for word in os.listdir(dataset_path):
        word_path = os.path.join(dataset_path, word)
        if os.path.isdir(word_path):
            features = []
            for file in os.listdir(word_path):
                if "train" in file:
                    file_path = os.path.join(word_path, file)
                    mfcc = extract_mfcc(file_path)
                    features.append(mfcc)
            data[word] = features
    return data


# ==========================================================
# 3. Treniranje HMM modela (broj stanja ovisi o duljini rečenice)
# ==========================================================

def choose_n_components(sentence, states_per_word=STATES_PER_WORD, min_states=5, max_states=20):
    n_words = len(sentence.replace("_", " ").split())
    n = n_words * states_per_word
    return max(min_states, min(n, max_states))


def train_models(training_data, states_per_word=STATES_PER_WORD):
    models = {}
    for word, samples in training_data.items():
        if not samples:
            print(f"PRESKAČEM '{word}' - nema trening snimaka (nema 'train' datoteka).")
            continue

        X = np.vstack(samples)
        lengths = [len(sample) for sample in samples]
        n_components = choose_n_components(word, states_per_word=states_per_word)

        model = hmm.GaussianHMM(
            n_components=n_components,
            covariance_type='diag',
            n_iter=100
        )
        model.fit(X, lengths)
        models[word] = model
        print(f"Model treniran za rečenicu: '{word}' (n_components={n_components}, {len(samples)} snimaka)")
    return models


# ==========================================================
# 4. Prepoznavanje i evaluacija
# ==========================================================

def recognize(file_path, models):
    mfcc = extract_mfcc(file_path)
    scores = {}
    for word, model in models.items():
        try:
            scores[word] = model.score(mfcc)
        except Exception:
            scores[word] = float("-inf")
    predicted_word = max(scores, key=scores.get)
    return predicted_word, scores


def evaluate_models(dataset_path, models):
    correct = 0
    total = 0

    for word in os.listdir(dataset_path):
        word_path = os.path.join(dataset_path, word)
        if not os.path.isdir(word_path):
            continue

        for file in os.listdir(word_path):
            if "test" in file:
                file_path = os.path.join(word_path, file)
                prediction, _ = recognize(file_path, models)

                total += 1
                if prediction == word:
                    correct += 1

                mark = "OK " if prediction == word else "GREŠKA"
                print(f"[{mark}] Stvarna: {word:20s} | Predikcija: {prediction}")

    accuracy = correct / total if total > 0 else 0
    print(f"\nTočnost: {accuracy:.2%} ({correct}/{total})")
    return accuracy


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":
    if not os.path.isdir(DATASET_PATH):
        print(f"Mapa '{DATASET_PATH}' ne postoji. Prvo organiziraj snimke "
              f"(vidi preimenuj_snimke.py) pa pokreni ponovno.")
        sys.exit(1)

    print("Učitavanje trening podataka...\n")
    training_data = load_training_data(DATASET_PATH)
    print(f"\nUčitano {len(training_data)} rečenica: {sorted(training_data.keys())}\n")

    print("Treniranje modela...\n")
    models = train_models(training_data)

    print("\nEvaluacija na test snimkama...\n")
    evaluate_models(DATASET_PATH, models)

    if len(sys.argv) > 1:
        test_file = sys.argv[1]
        print(f"\nPrepoznavanje datoteke: {test_file}")
        prediction, scores = recognize(test_file, models)
        print(f"Predikcija: {prediction}")
        top3 = sorted(scores.items(), key=lambda x: -x[1])[:3]
        print(f"Top-3: {top3}")