import pickle
import numpy as np

# Funktion zum Ausgeben von Informationen über ein Dictionary
def print_pickle_info(pickle_data, name):
    print(f"{name}:")
    if isinstance(pickle_data, dict):
        first_key = list(pickle_data.keys())[0]
        first_value = pickle_data[first_key]
        print(f"  First Key: {first_key}")
        print(f"  First Value: {first_value}")
        print(f"  Type of Data: {type(pickle_data)}")
        print(f"  Shape of Data: {len(pickle_data)} items")
        if isinstance(first_value, (list, np.ndarray)):
            print(f"  Shape of First Value: {first_value.shape if hasattr(first_value, 'shape') else 'N/A'}")
    else:
        print(f"  Type: {type(pickle_data)}")
        print(f"  Length: {len(pickle_data)}")
        print(f"  First element: {pickle_data[0]}")

# Load Pickle files and print info
pickle_files = [
    ('results/fiqa/queries.pkl', 'queries'),
    ('results/fiqa/qrels.pkl', 'qrels'),
    ('results/fiqa/chunks.pkl', 'chunks'),
    ('results/fiqa/corpus.pkl', 'corpus'),
    ('results/fiqa/query_embeddings.pkl', 'query_embeddings'),
    ('results/fiqa/chunk_embeddings.pkl', 'chunk_embeddings')
]

for file, name in pickle_files:
    with open(file, 'rb') as f:
        data = pickle.load(f)
        print_pickle_info(data, name)
