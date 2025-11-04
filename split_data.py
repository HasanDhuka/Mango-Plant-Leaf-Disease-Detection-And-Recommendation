import os
import shutil
from sklearn.model_selection import train_test_split
import argparse

def split_data(source_dir, train_dir, val_dir, test_dir, train_size=0.7, val_size=0.15, test_size=0.15):
    """Splits data from source_dir into train, validation, and test sets."""

    if not os.path.exists(train_dir):
        os.makedirs(train_dir)
    if not os.path.exists(val_dir):
        os.makedirs(val_dir)
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)

    files = [f for f in os.listdir(source_dir) if os.path.isfile(os.path.join(source_dir, f))]

    # Split into training and remaining
    train_files, remaining_files = train_test_split(files, test_size=(1 - train_size), random_state=42)

    # Split remaining into validation and testing
    val_files, test_files = train_test_split(remaining_files, test_size=(test_size / (val_size + test_size)), random_state=42)

    # Copy files
    for f in train_files:
        shutil.copy(os.path.join(source_dir, f), os.path.join(train_dir, f))
    for f in val_files:
        shutil.copy(os.path.join(source_dir, f), os.path.join(val_dir, f))
    for f in test_files:
        shutil.copy(os.path.join(source_dir, f), os.path.join(test_dir, f))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split dataset into train, validation, and test sets.")
    parser.add_argument("dataset_dir", type=str, help="Path to the dataset directory.")
    args = parser.parse_args()

    # Define classes to split
    classes_to_split = [d for d in os.listdir(args.dataset_dir) if os.path.isdir(os.path.join(args.dataset_dir, d))]

    for class_name in classes_to_split:
        source = os.path.join(args.dataset_dir, class_name)
        train_dest = f'dataset/train/{class_name}'
        val_dest = f'dataset/validation/{class_name}'
        test_dest = f'dataset/test/{class_name}'

        # Execute the split
        split_data(source, train_dest, val_dest, test_dest)
