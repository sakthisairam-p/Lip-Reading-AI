import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
import numpy as np

def train_model():
    pkl_filename = "dataset.pkl"
    print("=== Lip Reading Model Trainer ===")
    if not os.path.exists(pkl_filename):
        print(f"Error: {pkl_filename} not found!")
        print("Please run collect_data.py first to create your dataset.")
        return
        
    print(f"Loading data from {pkl_filename}...")
    try:
        with open(pkl_filename, 'rb') as f:
            data_list = pickle.load(f)
        df = pd.DataFrame(data_list)
    except Exception as e:
        print(f"Error loading {pkl_filename}: {e}")
        return
        
    if len(df) == 0:
        print("Error: The dataset is empty!")
        return

    if len(df) < 10:
        print("Warning: Your dataset is very small. Try to collect at least 15-20 samples per word for better accuracy.")
    
    # Check the labels dynamically collected
    labels = df['label'].unique()
    print(f"Found {len(labels)} unique words in dataset: {list(labels)}")
    print(f"Total samples: {len(df)}")
    
    if len(labels) < 2:
        print("Warning: You only have one word in the dataset! You need at least 2 words to make predictions.")
    
    # Feature extraction (40 length coordinate list)
    X = np.array(df['features'].tolist())
    y = df['label'].values
    
    # Split into train/test to show accuracy
    if len(df) >= 15:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    else:
        # If dataset is too small, use all for training
        X_train, y_train = X, y
        X_test, y_test = X, y
        
    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    clf.fit(X_train, y_train)
    
    # Test accuracy
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy on local test set: {accuracy * 100:.2f}%")
    
    model_filename = "english_words_model.pkl"
    print(f"\nSaving trained model to {model_filename}...")
    with open(model_filename, 'wb') as f:
        pickle.dump(clf, f)
        
    print("\n--- Training Complete! ---")
    print("You can now run 'python final_demo.py' to test your lip reading AI.")

if __name__ == "__main__":
    train_model()
