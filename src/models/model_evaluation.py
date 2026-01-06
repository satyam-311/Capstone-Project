import numpy as np
import pandas as pd
import pickle
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import logging
import mlflow
import mlflow.sklearn
import dagshub
import os
from src.logger import logging
from dotenv import load_dotenv

# --- Replacement Starts Here ---
load_dotenv()

repo_owner = os.getenv("DAGSHUB_USERNAME")
repo_name = os.getenv("DAGSHUB_REPO_NAME")
dagshub_token = os.getenv("DAGSHUB_TOKEN")

if repo_owner and repo_name and dagshub_token:
    # 1. MLflow authentication
    os.environ["MLFLOW_TRACKING_USERNAME"] = repo_owner
    os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
    
    # 2. DagsHub specialized token
    os.environ["DAGSHUB_USER_TOKEN"] = dagshub_token
    
    # 3. CRITICAL: Force non-interactive mode for CI/CD
    from dagshub.auth import add_app_token
    add_app_token(dagshub_token)

    # 4. Initialize
    dagshub.init(
        repo_owner=repo_owner, 
        repo_name=repo_name, 
        mlflow=True
    )
    
    mlflow.set_tracking_uri(f'https://dagshub.com/{repo_owner}/{repo_name}.mlflow')
else:
    # Fallback for local testing if env vars are missing
    logging.warning("Missing Env Vars. Local auth might be required.")
# --- Replacement Ends Here ---

def load_model(file_path: str):
    """Load the trained model from a file."""
    try:
        with open(file_path, 'rb') as file:
            model = pickle.load(file)
        logging.info('Model loaded from %s', file_path)
        return model
    except Exception as e:
        logging.error('Error loading model: %s', e)
        raise

def load_data(file_path: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        logging.info('Data loaded from %s', file_path)
        return df
    except Exception as e:
        logging.error('Error loading data: %s', e)
        raise

def evaluate_model(clf, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Evaluate the model."""
    try:
        y_pred = clf.predict(X_test)
        y_pred_proba = clf.predict_proba(X_test)[:, 1]

        metrics_dict = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'auc': roc_auc_score(y_test, y_pred_proba)
        }
        logging.info('Model evaluation metrics calculated')
        return metrics_dict
    except Exception as e:
        logging.error('Error during evaluation: %s', e)
        raise

def save_metrics(metrics: dict, file_path: str) -> None:
    """Save metrics to a JSON file."""
    try:
        # --- CRITICAL FIX: GitHub runner ke liye reports folder banana ---
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'w') as file:
            json.dump(metrics, file, indent=4)
        logging.info('Metrics saved to %s', file_path)
    except Exception as e:
        logging.error('Error saving metrics: %s', e)
        raise

def save_model_info(run_id: str, model_path: str, file_path: str) -> None:
    """Save model run info."""
    try:
        # --- CRITICAL FIX: Ensure directory exists ---
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        model_info = {'run_id': run_id, 'model_path': model_path}
        with open(file_path, 'w') as file:
            json.dump(model_info, file, indent=4)
        logging.debug('Model info saved to %s', file_path)
    except Exception as e:
        logging.error('Error saving model info: %s', e)
        raise

def main():
    mlflow.set_experiment("my-dvc-pipeline")
    with mlflow.start_run() as run:
        try:
            # Paths check karein (aapke structure ke hisaab se)
            clf = load_model('./models/model.pkl')
            test_data = load_data('./data/processed/test_bow.csv')
            
            X_test = test_data.iloc[:, :-1].values
            y_test = test_data.iloc[:, -1].values

            metrics = evaluate_model(clf, X_test, y_test)
            
            # Save files
            save_metrics(metrics, 'reports/metrics.json')
            save_model_info(run.info.run_id, "model", 'reports/experiment_info.json')
            
            # MLflow Logging
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)
            
            if hasattr(clf, 'get_params'):
                mlflow.log_params(clf.get_params())
            
            mlflow.sklearn.log_model(clf, "model")
            mlflow.log_artifact('reports/metrics.json')

        except Exception as e:
            logging.error('Process failed: %s', e)
            print(f"Error: {e}")

if __name__ == '__main__':
    main()