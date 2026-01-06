# load test + signature test + performance test
import unittest
import mlflow
import os
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pickle
import dagshub
from dotenv import load_dotenv

# Load credentials
load_dotenv()

class TestModelLoading(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # --- DYNAMIC AUTH SETUP (Automated for CICD) ---
        repo_owner = os.getenv("DAGSHUB_USERNAME")
        repo_name = os.getenv("DAGSHUB_REPO_NAME")
        dagshub_token = os.getenv("DAGSHUB_TOKEN")

        if not dagshub_token:
             raise EnvironmentError("DAGSHUB_TOKEN environment variable is not set")

        # Set MLflow environment variables
        os.environ["MLFLOW_TRACKING_USERNAME"] = repo_owner
        os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
        os.environ["DAGSHUB_USER_TOKEN"] = dagshub_token

        # Force non-interactive auth for GitHub Actions
        from dagshub.auth import add_app_token
        add_app_token(dagshub_token)

        # Initialize DagsHub
        dagshub.init(repo_owner=repo_owner, repo_name=repo_name, mlflow=True)
        mlflow.set_tracking_uri(f'https://dagshub.com/{repo_owner}/{repo_name}.mlflow')

        # --- MODEL LOADING ---
        cls.new_model_name = "my_model"
        # Try to get latest Staging version
        cls.new_model_version = cls.get_latest_model_version(cls.new_model_name)
        
        if not cls.new_model_version:
            raise RuntimeError(f"No Staging version found for {cls.new_model_name}")

        cls.new_model_uri = f'models:/{cls.new_model_name}/{cls.new_model_version}'
        cls.new_model = mlflow.pyfunc.load_model(cls.new_model_uri)

        # Load the vectorizer (Local path as per your structure)
        cls.vectorizer = pickle.load(open('models/vectorizer.pkl', 'rb'))

        # Load holdout test data
        cls.holdout_data = pd.read_csv('data/processed/test_bow.csv')

    @staticmethod
    def get_latest_model_version(model_name, stage="Staging"):
        client = mlflow.MlflowClient()
        latest_version = client.get_latest_versions(model_name, stages=[stage])
        return latest_version[0].version if latest_version else None

    def test_model_loaded_properly(self):
        self.assertIsNotNone(self.new_model)

    def test_model_signature(self):
        # Create a dummy input based on vectorizer
        input_text = "hi how are you"
        input_data = self.vectorizer.transform([input_text])
        input_df = pd.DataFrame(input_data.toarray())

        # Predict to verify signature
        prediction = self.new_model.predict(input_df)

        self.assertEqual(input_df.shape[1], len(self.vectorizer.get_feature_names_out()))
        self.assertEqual(len(prediction), input_df.shape[0])

    def test_model_performance(self):
        # Extract features and labels
        X_holdout = self.holdout_data.iloc[:, 0:-1]
        y_holdout = self.holdout_data.iloc[:, -1]

        y_pred_new = self.new_model.predict(X_holdout)

        # Calculate metrics
        accuracy_new = accuracy_score(y_holdout, y_pred_new)
        
        # Thresholds
        expected_accuracy = 0.40
        self.assertGreaterEqual(accuracy_new, expected_accuracy, f'Accuracy should be at least {expected_accuracy}')

if __name__ == "__main__":
    unittest.main()