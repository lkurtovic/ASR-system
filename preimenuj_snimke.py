"""
Prođe kroz dataset/<rečenica>/ mape i preimenuje datoteke unutra:
- prvih 7 (po abecednom/prirodnom redoslijedu) -> train1.wav ... train7.wav
- zadnjih 3                                    -> test1.wav ... test3.wav

Pokreni iz mape GDJE SE NALAZI "dataset" folder.

NAPOMENA: ovo pretpostavlja da svaka podmapa u dataset/ već ima TOČNO 10
datoteka (bilo kojeg imena, npr. izvorne snimke koje si tamo ubacio). Ako ih
ima manje/više, skripta te upozori i preskoči tu mapu (radije nego da nagađa
i eventualno pokvari raspored).
"""

import os
import re

DATASET_DIR = "dataset"
N_TRAIN = 7
N_TEST = 3


def natural_sort_key(filename):
    """Sortira 'file2.wav' prije 'file10.wav' (ne kao obični string sort
    gdje bi '10' ispalo prije '2')."""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", filename)]


def rename_folder(folder_path):
    files = [f for f in os.listdir(folder_path)
             if os.path.isfile(os.path.join(folder_path, f))]
    files.sort(key=natural_sort_key)

    expected = N_TRAIN + N_TEST
    if len(files) != expected:
        print(f"  PRESKAČEM '{folder_path}' - ima {len(files)} datoteka, "
              f"očekivano točno {expected} ({N_TRAIN} train + {N_TEST} test).")
        return

    temp_names = []
    for i, filename in enumerate(files):
        ext = os.path.splitext(filename)[1]
        old_path = os.path.join(folder_path, filename)
        temp_path = os.path.join(folder_path, f"__tmp{i}__{ext}")
        os.rename(old_path, temp_path)
        temp_names.append(temp_path)

    for i, temp_path in enumerate(temp_names):
        ext = os.path.splitext(temp_path)[1]
        if i < N_TRAIN:
            final_name = f"train{i + 1}{ext}"
        else:
            final_name = f"test{i - N_TRAIN + 1}{ext}"
        final_path = os.path.join(folder_path, final_name)
        os.rename(temp_path, final_path)

    print(f"  OK '{folder_path}': {N_TRAIN} -> train1..train{N_TRAIN}, "
          f"{N_TEST} -> test1..test{N_TEST}")


def main():
    if not os.path.isdir(DATASET_DIR):
        print(f"Mapa '{DATASET_DIR}' ne postoji u trenutnom direktoriju.")
        return

    subfolders = [os.path.join(DATASET_DIR, d) for d in os.listdir(DATASET_DIR)
                  if os.path.isdir(os.path.join(DATASET_DIR, d))]

    if not subfolders:
        print(f"Nema podmapa unutar '{DATASET_DIR}'.")
        return

    print(f"Pronađeno {len(subfolders)} podmapa u '{DATASET_DIR}'.\n")
    for folder in sorted(subfolders):
        rename_folder(folder)

    print("\nGotovo.")


if __name__ == "__main__":
    main()