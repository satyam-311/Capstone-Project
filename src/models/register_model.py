import json
import mlflow
import logging
from src.logger import logging
import os
import dagshub
from dotenv import load_dotenv

# 1. Initialize dotenv
load_dotenv() 

import warnings
warnings.simplefilter("ignore", UserWarning)
warnings.filterwarnings("ignore")

# --- Replacement Starts Here ---
repo_owner = os.getenv("DAGSHUB_USERNAME")
repo_name = os.getenv("DAGSHUB_REPO_NAME")
dagshub_token = os.getenv("DAGSHUB_TOKEN")

if repo_owner and repo_name and dagshub_token:
    # MLflow authentication ke liye variables set karein
    os.environ["MLFLOW_TRACKING_USERNAME"] = repo_owner
    os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
    os.environ["DAGSHUB_USER_TOKEN"] = dagshub_token

    # CRITICAL: Force non-interactive mode for GitHub Actions
    from dagshub.auth import add_app_token
    add_app_token(dagshub_token)

    # Initialize DagsHub
    dagshub.init(
        repo_owner=repo_owner, 
        repo_name=repo_name, 
        mlflow=True
    )
    
    # Tracking URI set karein
    mlflow.set_tracking_uri(f'https://dagshub.com/{repo_owner}/{repo_name}.mlflow')
else:
    logging.error("Missing DAGSHUB environment variables. Model registration might fail.")
# --- Replacement Ends Here ---

def load_model_info(file_path: str) -> dict:
    """Load the model info from a JSON file."""
    try:
        with open(file_path, 'r') as file:
            model_info = json.load(file)
        logging.debug('Model info loaded from %s', file_path)
        return model_info
    except Exception as e:
        logging.error('Unexpected error loading model info: %s', e)
        raise

def register_model(model_name: str, model_info: dict):
    """Register the model to the MLflow Model Registry."""
    try:
        model_uri = f"runs:/{model_info['run_id']}/{model_info['model_path']}"
        
        # Register the model
        model_version = mlflow.register_model(model_uri, model_name)
        
        # Transition stage
        client = mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Staging"
        )
        
        logging.debug(f'Model {model_name} version {model_version.version} registered.')
    except Exception as e:
        logging.error('Error during model registration: %s', e)
        raise

def main():
    try:
        model_info_path = 'reports/experiment_info.json'
        model_info = load_model_info(model_info_path)
        
        model_name = "my_model"
        register_model(model_name, model_info)
    except Exception as e:
        logging.error('Failed to complete the model registration process: %s', e)
        print(f"Error: {e}")

if __name__ == '__main__':
    main()