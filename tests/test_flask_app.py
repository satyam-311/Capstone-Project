import unittest
import os
import dagshub
from dotenv import load_dotenv

# --- AUTH SETUP FOR TESTS ---
# Ye zaroori hai kyunki jab 'app' import hoga, toh wo DagsHub se model mangega
load_dotenv()

repo_owner = os.getenv("DAGSHUB_USERNAME")
repo_name = os.getenv("DAGSHUB_REPO_NAME")
dagshub_token = os.getenv("DAGSHUB_TOKEN")

if repo_owner and repo_name and dagshub_token:
    # Set credentials for the imported app to use
    os.environ["MLFLOW_TRACKING_USERNAME"] = repo_owner
    os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
    os.environ["DAGSHUB_USER_TOKEN"] = dagshub_token
    
    # Non-interactive login for CI/CD
    from dagshub.auth import add_app_token
    add_app_token(dagshub_token)
    
    dagshub.init(repo_owner=repo_owner, repo_name=repo_name, mlflow=True)

# Ab app ko import karein
from app import app 

class FlaskAppTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Testing mode on karein taaki errors clear dikhein
        app.config['TESTING'] = True
        cls.client = app.test_client()

    def test_home_page(self):
        """Test if home page loads correctly."""
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'<title>Sentiment Analysis</title>', response.data)

    def test_predict_page(self):
        """Test if prediction works."""
        # Note: 'text' wahi name hona chahiye jo aapke index.html ke form mein hai
        response = self.client.post('/predict', data=dict(text="I love this!"))
        self.assertEqual(response.status_code, 200)
        # Check if output contains expected sentiment labels
        self.assertTrue(
            b'Positive' in response.data or b'Negative' in response.data or b'1' in response.data or b'0' in response.data,
            "Response should contain sentiment result"
        )

if __name__ == '__main__':
    unittest.main()