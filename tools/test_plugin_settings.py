import subprocess
import json
import os
import tempfile
import unittest

def run_bridge(settings_content: str) -> subprocess.CompletedProcess:
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tf:
        tf.write(settings_content)
        temp_path = tf.name
    
    try:
        result = subprocess.run(
            ['python3', 'tools/settings_bridge.py', temp_path],
            capture_output=True,
            text=True
        )
        return result
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

class TestPluginSettings(unittest.TestCase):

    def test_valid_settings(self):
        settings = {
            "provider": "nan",
            "fusion": "rrf",
            "rerankDepth": 15,
            "topK": 5,
            "cachePath": "/tmp/cache.json",
            "engramDb": "~/.engram/engram.db",
            "useEngramCandidates": True,
            "timeoutSeconds": 60,
            "maxRetries": 3
        }
        result = run_bridge(json.dumps(settings))
        self.assertEqual(result.returncode, 0)
        
        # Check if all expected env vars are present
        lines = result.stdout.strip().split('\n')
        self.assertIn("NAN_PROVIDER=nan", lines)
        self.assertIn("NAN_FUSION=rrf", lines)
        self.assertIn("NAN_RERANK_DEPTH=15", lines)
        self.assertIn("NAN_TOP_K=5", lines)
        self.assertIn("NAN_CACHE_PATH=/tmp/cache.json", lines)
        self.assertIn("NAN_ENGRAM_DB=~/.engram/engram.db", lines)
        self.assertIn("NAN_USE_ENGRAM_CANDIDATES=true", lines)
        self.assertIn("NAN_TIMEOUT=60", lines)
        self.assertIn("NAN_MAX_RETRIES=3", lines)

    def test_invalid_enum(self):
        settings = {
            "fusion": "banana"
        }
        result = run_bridge(json.dumps(settings))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Validation Error", result.stderr)
        self.assertIn("invalid value 'banana'", result.stderr)

    def test_invalid_type(self):
        settings = {
            "topK": "not-an-int"
        }
        result = run_bridge(json.dumps(settings))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must be an integer", result.stderr)

    def test_defaults_on_missing_keys(self):
        # Only one key present
        settings = {
            "provider": "nan"
        }
        result = run_bridge(json.dumps(settings))
        self.assertEqual(result.returncode, 0)
        lines = result.stdout.strip().split('\n')
        self.assertEqual(len(lines), 1)
        self.assertIn("NAN_PROVIDER=nan", lines)

    def test_reviewMode_handling(self):
        # reviewMode is not an env var, so it shouldn't appear in output
        # but it should pass validation
        settings = {
            "reviewMode": True
        }
        result = run_bridge(json.dumps(settings))
        self.assertEqual(result.returncode, 0)
        self.assertNotIn("reviewMode", result.stdout)

        # But it should fail if invalid
        settings_bad = {
            "reviewMode": "not-a-bool"
        }
        result_bad = run_bridge(json.dumps(settings_bad))
        self.assertNotEqual(result_bad.returncode, 0)
        self.assertIn("must be a boolean", result_bad.stderr)

if __name__ == "__main__":
    unittest.main()
