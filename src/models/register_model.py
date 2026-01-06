# register model

import json
import mlflow
import logging
from src.logger import logging
import os
import dagshub
from dotenv import load_dotenv  # 1. Added import

# Load environment variables from .env
load_dotenv() # 2. Initialize dotenv

import warnings
warnings.simplefilter("ignore", UserWarning)
warnings.filterwarnings("ignore")

# Below code block is for setup using .env values
# -------------------------------------------------------------------------------------
# Use dagshub.init for seamless authentication without hardcoding tokens
dagshub.init(
    repo_owner=os.getenv("DAGSHUB_USERNAME"), 
    repo_name=os.getenv("DAGSHUB_REPO_NAME"), 
    mlflow=True
)

dagshub_url = "https://dagshub.com"
repo_owner = os.getenv("DAGSHUB_USERNAME") # 3. Dynamic from .env
repo_name = os.getenv("DAGSHUB_REPO_NAME") # 4. Dynamic from .env

# Set up MLflow tracking URI
mlflow.set_tracking_uri(f'{dagshub_url}/{repo_owner}/{repo_name}.mlflow')
# -------------------------------------------------------------------------------------


# ... rest of your functions (load_model_info, register_model) remain exactly the same ...

def load_model_info(file_path: str) -> dict:
    """Load the model info from a JSON file."""
    try:
        with open(file_path, 'r') as file:
            model_info = json.load(file)
        logging.debug('Model info loaded from %s', file_path)
        return model_info
    except FileNotFoundError:
        logging.error('File not found: %s', file_path)
        raise
    except Exception as e:
        logging.error('Unexpected error occurred while loading the model info: %s', e)
        raise

def register_model(model_name: str, model_info: dict):
    """Register the model to the MLflow Model Registry."""
    try:
        model_uri = f"runs:/{model_info['run_id']}/{model_info['model_path']}"
        
        # Register the model
        model_version = mlflow.register_model(model_uri, model_name)
        
        # Transition the model to "Staging" stage
        client = mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Staging"
        )
        
        logging.debug(f'Model {model_name} version {model_version.version} registered and transitioned to Staging.')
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
