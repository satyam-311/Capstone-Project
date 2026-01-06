import unittest
import os
import sys
import dagshub
from dotenv import load_dotenv

# --- CRITICAL PATH FIX ---
# Python ko batao ki 'flask_app' folder ke andar app.py chhupa hai
# Hum root directory ko path mein add kar rahe hain
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'flask_app'))

# --- AUTH SETUP FOR TESTS ---
load_dotenv()

repo_owner = os.getenv("DAGSHUB_USERNAME")
repo_name = os.getenv("DAGSHUB_REPO_NAME")
dagshub_token = os.getenv("DAGSHUB_TOKEN")

if repo_owner and repo_name and dagshub_token:
    # Set credentials taaki imported app DagsHub se connect kar sake
    os.environ["MLFLOW_TRACKING_USERNAME"] = repo_owner
    os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
    os.environ["DAGSHUB_USER_TOKEN"] = dagshub_token
    
    # Non-interactive login for GitHub Actions
    from dagshub.auth import add_app_token
    add_app_token(dagshub_token)
    
    dagshub.init(repo_owner=repo_owner, repo_name=repo_name, mlflow=True)

# AB APP KO IMPORT KAREIN (Path fix ke baad ye error nahi dega)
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
        # 'text' field wahi hona chahiye jo aapke index.html mein hai
        response = self.client.post('/predict', data=dict(text="I love this!"))
        self.assertEqual(response.status_code, 200)
        
        # Check if output contains sentiment labels
        sentiment_found = any(word in response.data for word in [b'Positive', b'Negative', b'1', b'0'])
        self.assertTrue(sentiment_found, "Response should contain sentiment result")

if __name__ == '__main__':
    unittest.main()