import subprocess
import json
import sys
import os
import traceback

def test_mcp():
    # Path to the server
    current_dir = os.path.dirname(os.path.abspath(__file__))
    server_script = os.path.join(current_dir, "smart_retrieval_mcp.py")

    # Start the server. Tests run with NAN_TELEMETRY_MODE=test so the
    # harness's own telemetry events are tagged `test: true` and can be
    # pruned from the live log later (telemetry_tool.py prune --test).
    env = dict(os.environ)
    env["NAN_TELEMETRY_MODE"] = "test"
    process = subprocess.Popen(
        [sys.executable, server_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1, # line buffered
        env=env,
    )

    def send_request(request):
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.flush()
        
        # Read response
        while True:
            line = process.stdout.readline()
            if not line:
                raise EOFError("Server closed stdout")
            try:
                resp = json.loads(line)
                return resp
            except json.JSONDecodeError:
                continue # Skip non-JSON lines if any

    try:
        # 1. Initialize
        init_req = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        init_resp = send_request(init_req)
        assert init_resp["id"] == 1
        assert "result" in init_resp
        print("PASSED: initialize")

        # 2. List tools
        list_req = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        list_resp = send_request(list_req)
        assert list_resp["id"] == 2
        assert len(list_resp["result"]["tools"]) == 2
        print("PASSED: tools/list")

        # 3. Call smart_search (with keyword_results to avoid Engram dependencies in test)
        search_req = {
            "jsonrpc": "2.0", 
            "id": 3, 
            "method": "tools/call", 
            "params": {
                "name": "smart_search",
                "arguments": {
                    "query": "test query",
                    "top_k": 1,
                    "keyword_results": [{"id": 1, "content": "test content", "keyword_score": 0.5}]
                }
            }
        }
        search_resp = send_request(search_req)
        assert search_resp["id"] == 3
        # The results should be enhanced. Since we didn't provide a provider that works,
        # it will fall back to KeywordProvider.
        assert "result" in search_resp
        assert "content" in search_resp["result"]
        print("PASSED: smart_search (keyword fallback)")

        # 4. Call find_related
        rel_req = {
            "jsonrpc": "2.0", 
            "id": 4, 
            "method": "tools/call", 
            "params": {
                "name": "find_related",
                "arguments": {
                    "obs_id": 1,
                    "content": "test content",
                    "corpus": [{"id": 1, "content": "test content"}, {"id": 2, "content": "other content"}],
                    "top_k": 1
                }
            }
        }
        # Note: find_related will try to use the provider (NaNProvider)
        # If NAN_API_KEY is not set, it will fall back to KeywordProvider.
        # Since KeywordProvider is used, it should return [] or something without error.
        rel_resp = send_request(rel_req)
        assert rel_resp["id"] == 4
        assert "result" in rel_resp
        print("PASSED: find_related")

        # 5. Test error handling (missing parameter)
        err_req = {
            "jsonrpc": "2.0", 
            "id": 5, 
            "method": "tools/call", 
            "params": {
                "name": "smart_search",
                "arguments": {} # missing query
            }
        }
        err_resp = send_request(err_req)
        assert err_resp["id"] == 5
        assert "error" in err_resp
        print("PASSED: error handling (missing param)")

    except Exception as e:
        print(f"FAILED: {e}")
        traceback.print_exc()
        sys.exit(1)
    finally:
        process.stdin.close()
        process.terminate()
        process.wait()

if __name__ == "__main__":
    test_mcp()
