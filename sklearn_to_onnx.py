import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from skl2onnx import to_onnx
import joblib

# 1. Train your scikit-learn model
model = joblib.load('exhale_classification.joblib')

# 2. Convert to ONNX format (pass a slice of training data for type inference)
onnx_model = to_onnx(model, X[:1])

# 3. Save the serialized model file
with open("random_forest.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())