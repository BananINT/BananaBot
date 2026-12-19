# initializes, lists no tools, ignores SIGTERM and stdin EOF
import sys, json, signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
for line in sys.stdin:
    msg = json.loads(line)
    m = msg.get("method")
    if m == "initialize":
        print(json.dumps({"jsonrpc":"2.0","id":msg["id"],"result":{"protocolVersion":msg["params"]["protocolVersion"],"capabilities":{"tools":{}},"serverInfo":{"name":"s","version":"1"}}}), flush=True)
    elif m == "tools/list":
        print(json.dumps({"jsonrpc":"2.0","id":msg["id"],"result":{"tools":[]}}), flush=True)
    elif "id" in msg:
        print(json.dumps({"jsonrpc":"2.0","id":msg["id"],"error":{"code":-32601,"message":"no"}}), flush=True)
while True: time.sleep(1)
