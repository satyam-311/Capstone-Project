# promote model
import os
import mlflow
import dagshub
from dotenv import load_dotenv
from src.logger import logging

# Load environment variables (.env locally or Secrets in GitHub)
load_dotenv()

def promote_model():
    # --- AUTH SETUP (Sahi naming convention ke sath) ---
    repo_owner = os.getenv("DAGSHUB_USERNAME")
    repo_name = os.getenv("DAGSHUB_REPO_NAME")
    dagshub_token = os.getenv("DAGSHUB_TOKEN")

    if not dagshub_token:
        logging.error("DAGSHUB_TOKEN environment variable is not set")
        raise EnvironmentError("DAGSHUB_TOKEN environment variable is not set")

    # MLflow Auth set karein
    os.environ["MLFLOW_TRACKING_USERNAME"] = repo_owner
    os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
    os.environ["DAGSHUB_USER_TOKEN"] = dagshub_token

    # Non-interactive login for GitHub Actions
    from dagshub.auth import add_app_token
    add_app_token(dagshub_token)

    # Initialize Tracking URI
    dagshub.init(repo_owner=repo_owner, repo_name=repo_name, mlflow=True)
    mlflow.set_tracking_uri(f'https://dagshub.com/{repo_owner}/{repo_name}.mlflow')

    client = mlflow.MlflowClient()
    model_name = "my_model"

    try:
        # 1. Get the latest version in staging
        staging_versions = client.get_latest_versions(model_name, stages=["Staging"])
        if not staging_versions:
            logging.warning(f"No staging version found for {model_name}")
            return
        
        latest_version_staging = staging_versions[0].version

        # 2. Archive the current production model
        prod_versions = client.get_latest_versions(model_name, stages=["Production"])
        for version in prod_versions:
            client.transition_model_version_stage(
                name=model_name,
                version=version.version,
                stage="Archived"
            )
            logging.info(f"Archived Production version {version.version}")

        # 3. Promote the new model to production
        client.transition_model_version_stage(
            name=model_name,
            version=latest_version_staging,
            stage="Production"
        )
        print(f"Model version {latest_version_staging} promoted to Production")
        logging.info(f"Model version {latest_version_staging} promoted to Production")

    except Exception as e:
        logging.error(f"Error during model promotion: {e}")
        raise

if __name__ == "__main__":
    promote_model()