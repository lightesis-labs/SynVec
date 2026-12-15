"""Máy chủ MCP (stdio) để công cụ AI dùng SynVec qua HTTP. Chỉ dùng thư viện chuẩn + synvec.client.

  SYNVEC_URL=http://127.0.0.1:7700 SYNVEC_KEY=<khoá> python -m synvec mcp [--allow-write]

Mặc định chỉ có công cụ đọc; --allow-write thêm upsert, add_if_new và delete (khoá cũng phải có quyền write). Theo chuẩn MCP
2026-07-28 (mỗi yêu cầu tự mang phiên bản, có server/discover) và các bản cũ hơn (bắt đầu bằng initialize).
Đầu ra chuẩn chỉ dành cho thông điệp MCP; nhật ký ghi ra đầu lỗi chuẩn.
"""
import argparse
import http.client
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from .client import Client, SynVecError

MODERN = ("2026-07-28",)
LEGACY = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")       # mới nhất đứng đầu
META = "io.modelcontextprotocol/"
SERVER_INFO = dict(name="synvec", version="0.1.0")
INSTRUCTIONS = ("Tools for a SynVec vector database. Call list_collections first; collection_info gives the vector "
                "dimension, the filterable columns (plain name = 32-bit integer, or {name, type: text | tags}), "
                "whether rows can expire (ttl) and the names of stored score programs. Text search needs models "
                "configured on the server; otherwise send a vector of exactly that dimension.")
PARSE_ERROR, INVALID_REQUEST, NO_METHOD, BAD_PARAMS, INTERNAL, BAD_VERSION = -32700, -32600, -32601, -32602, -32603, -32022

NAME = {"type": "string", "description": "Collection name"}
COUNT = {"type": "integer", "minimum": 1, "default": 10, "description": "Number of results"}
FILTER = {"type": "object", "description": (
    'Conditions over columns, all must hold. Integer: 5, [low, high] or {"in": [..]}. Text: "a" or {"in": [..]}. '
    'Tags: "a", {"any": [..]} or {"all": [..]}. {"not": condition} negates one; "$or", "$and": [filters] and '
    '"$not": filter combine them.')}
VECTOR = {"type": "array", "items": {"type": "number"}, "description": "Query vector"}
IDS = {"type": "array", "items": {"type": "integer"}, "description": "Row ids (64-bit integers)"}
TEXTS = {"type": "array", "items": {"type": "string"}, "description": "One text per id"}
VECTORS = {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "One vector per id"}
COLUMNS = {"type": "object", "description": "{column: [one value per id]}: integer, string (text column) or list of "
                                            "strings (tags column)"}
TTL = {"type": "number", "description": "Seconds these rows live (only for collections created with ttl)"}
EXCLUDE = {"type": "array", "items": {"type": "integer"}, "description": "Row ids to leave out, e.g. already seen"}
# Tham số của công cụ search chuyển nguyên cho Client.search (máy chủ kiểm giá trị).
SEARCH_OPTIONS = dict(
    rerank={"type": "boolean", "description": "Rerank by text (server-side model)"},
    min_score={"type": "number", "description": "Drop results scoring below this"},
    group_by={"type": "string", "description": "Integer or text column: keep only the best row per value"},
    diversity={"type": "number", "minimum": 0, "description": "0 to 1; higher returns less similar results"},
    exclude_ids=EXCLUDE,
    program={"type": "string", "description": "Stored score program to rank by (see list_programs)"},
    args={"type": "object", "description": "Arguments of that program"})


def schema(required=(), **properties):
    return dict(type="object", properties=properties, required=list(required), additionalProperties=False)


def tool(name, description, input_schema, write=False, destructive=False):
    return dict(name=name, description=description, inputSchema=input_schema,
                annotations=dict(readOnlyHint=not write, destructiveHint=destructive, openWorldHint=False)), write


TOOLS = [
    tool("list_collections", "List the collections this key can see.", schema()),
    tool("collection_info", "Dimension, filter columns and row count of a collection.",
         schema(["collection"], collection=NAME)),
    tool("list_programs", "Stored score programs of a collection: source code and argument types.",
         schema(["collection"], collection=NAME)),
    tool("search", "Nearest rows by meaning. Give either text (server-side model) or vector.",
         schema(["collection"], collection=NAME, text={"type": "string", "description": "Query text"},
                vector=VECTOR, k=COUNT, filter=FILTER, **SEARCH_OPTIONS,
                with_text={"type": "boolean", "default": True, "description": "Return stored texts"})),
    tool("keyword_search", "Full-text search over stored texts; with a vector or hybrid=true it mixes both rankings.",
         schema(["collection", "query"], collection=NAME, query={"type": "string"}, k=COUNT, filter=FILTER,
                mode={"type": "string", "enum": ["any", "all"], "default": "any"}, vector=VECTOR,
                hybrid={"type": "boolean", "description": "Embed the query on the server and mix rankings"},
                exclude_ids=EXCLUDE, with_text={"type": "boolean", "default": True})),
    tool("upsert", "Insert or replace rows. Give texts (server-side model) or vectors, or both.",
         schema(["collection", "ids"], collection=NAME, ids=IDS, texts=TEXTS, vectors=VECTORS, columns=COLUMNS,
                ttl_s=TTL),
         write=True, destructive=True),
    tool("add_if_new", "Insert only rows that are not stored yet: skips an id that exists and a row too similar to a "
         "stored one (handy to avoid saving the same memory twice).",
         schema(["collection", "ids", "min_score"], collection=NAME, ids=IDS, texts=TEXTS, vectors=VECTORS,
                min_score={"type": "number", "description": "Similarity at or above which a row counts as stored"},
                columns=COLUMNS, ttl_s=TTL, filter=FILTER,
                same={"type": "array", "items": {"type": "string"},
                      "description": "Only rows equal in these integer or text columns count as duplicates"}),
         write=True),
    tool("delete", "Delete rows by id.", schema(["collection", "ids"], collection=NAME, ids=IDS),
         write=True, destructive=True),
]

TYPES = {"object": dict, "array": list, "string": str, "integer": int, "number": (int, float), "boolean": bool}


def problem(value, rule, where="arguments"):
    """Lỗi đầu tiên của `value` theo phần JSON Schema mà các công cụ ở trên dùng; None nếu hợp lệ."""
    kind = rule.get("type")
    if kind and (not isinstance(value, TYPES[kind]) or isinstance(value, bool) != (kind == "boolean")):
        return f"{where} must be of type {kind}"
    if "enum" in rule and value not in rule["enum"]:
        return f"{where} must be one of {rule['enum']}"
    if "minimum" in rule and value < rule["minimum"]:
        return f"{where} must be at least {rule['minimum']}"
    if kind == "array" and "items" in rule:
        for i, item in enumerate(value):
            found = problem(item, rule["items"], f"{where}[{i}]")
            if found:
                return found
    if kind == "object" and "properties" in rule:
        for name in rule["required"]:
            if name not in value:
                return f"{where}.{name} is required"
        for name, item in value.items():
            if name not in rule["properties"]:
                return f"{where}.{name} is not a known argument"
            found = problem(item, rule["properties"][name], f"{where}.{name}")
            if found:
                return found
    return None


def run_tool(client, name, args):
    """Gọi SynVec; trả đối tượng JSON."""
    if name == "list_collections":
        return dict(collections=client.list())
    col = args["collection"]
    if name == "collection_info":
        return client.info(col)
    if name == "list_programs":
        return dict(programs=client.programs(col))
    if name == "search":
        options = {key: args[key] for key in SEARCH_OPTIONS if key in args}
        return dict(hits=client.search(col, args.get("vector"), args.get("k", 10), args.get("filter"),
                                       text=args.get("text"), with_text=args.get("with_text", True), **options))
    if name == "keyword_search":
        options = {key: args[key] for key in ("hybrid", "exclude_ids") if key in args}
        return dict(hits=client.keyword_search(col, args["query"], args.get("k", 10), args.get("filter"),
                                               mode=args.get("mode", "any"), vector=args.get("vector"),
                                               with_text=args.get("with_text", True), **options))
    if name == "upsert":
        return client.upsert(col, args["ids"], args.get("vectors"), args.get("columns"), args.get("texts"),
                             args.get("ttl_s"))
    if name == "add_if_new":
        return client.add_if_new(col, args["ids"], args.get("vectors"), args["min_score"], args.get("columns"),
                                 args.get("texts"), args.get("ttl_s"), args.get("filter"), args.get("same", ()))
    return client.delete(col, args["ids"])


class RpcError(Exception):
    def __init__(self, code, message, data=None):
        super().__init__(message)
        self.code, self.data = code, data


def error_message(request_id, error):
    body = dict(code=error.code, message=str(error))
    if error.data is not None:
        body["data"] = error.data
    return dict(id=request_id, error=body)


class McpServer:
    def __init__(self, client, allow_write, output):
        """output: luồng nhị phân nhận thông điệp MCP."""
        self.client, self.output = client, output
        self.tools = {t["name"]: t for t, write in TOOLS if allow_write or not write}
        self.legacy = False                 # bên gọi đã mở bằng initialize
        self.lock = threading.Lock()
        self.pending, self.cancelled = set(), set()

    def send(self, message):
        data = json.dumps(dict(jsonrpc="2.0", **message), ensure_ascii=True, separators=(",", ":")).encode()
        with self.lock:
            self.output.write(data + b"\n")
            self.output.flush()

    def check_era(self, method, params):
        """Yêu cầu theo chuẩn mới tự mang phiên bản trong _meta; chuẩn cũ phải mở bằng initialize."""
        meta = params.get("_meta")
        version = meta.get(META + "protocolVersion") if isinstance(meta, dict) else None
        if version is None:
            if method in ("initialize", "ping") or self.legacy:
                return False
            raise RpcError(BAD_PARAMS, f"missing _meta {META}protocolVersion")
        if version not in MODERN:
            raise RpcError(BAD_VERSION, "Unsupported protocol version",
                           dict(supported=list(MODERN), requested=version))
        if not isinstance(meta.get(META + "clientCapabilities"), dict):
            raise RpcError(BAD_PARAMS, f"missing _meta {META}clientCapabilities")
        return True

    def respond(self, method, params):
        modern = self.check_era(method, params)
        result = {}
        if method == "initialize" and not modern:
            self.legacy = True
            asked = params.get("protocolVersion")
            return dict(protocolVersion=asked if asked in LEGACY else LEGACY[0], capabilities=dict(tools={}),
                        serverInfo=SERVER_INFO, instructions=INSTRUCTIONS)
        if method == "ping" and not modern:
            return {}
        if method == "server/discover" and modern:
            result = dict(supportedVersions=list(MODERN), capabilities=dict(tools={}), instructions=INSTRUCTIONS,
                          ttlMs=3600000, cacheScope="private")
        elif method == "tools/list":
            result = dict(tools=list(self.tools.values()))
            if modern:
                result.update(ttlMs=3600000, cacheScope="private")
        elif method == "tools/call":
            result = self.call_tool(params)
        else:
            raise RpcError(NO_METHOD, f"method not found: {method}")
        if modern:
            result.update(resultType="complete", _meta={META + "serverInfo": SERVER_INFO})
        return result

    def call_tool(self, params):
        name, args = params.get("name"), params.get("arguments", {})
        if not isinstance(name, str) or name not in self.tools:
            raise RpcError(BAD_PARAMS, f"Unknown tool: {name}")
        wrong = problem(args, self.tools[name]["inputSchema"])
        if wrong is None:
            try:
                out = run_tool(self.client, name, args)
                return dict(content=[dict(type="text", text=json.dumps(out, ensure_ascii=False))],
                            structuredContent=out, isError=False)
            except SynVecError as e:
                wrong = f"SynVec refused the request: {e}"
            except (OSError, http.client.HTTPException) as e:
                wrong = f"cannot reach SynVec at {self.client.url}: {e!r}"
            except (ValueError, TypeError, OverflowError) as e:      # vector lởm chởm, số quá lớn...
                wrong = f"invalid arguments: {e}"
        return dict(content=[dict(type="text", text=wrong)], isError=True)

    def handle(self, request_id, method, params):
        try:
            reply = dict(id=request_id, result=self.respond(method, params))
        except RpcError as e:
            reply = error_message(request_id, e)
        except Exception as e:
            print("[synvec mcp]", repr(e), file=sys.stderr, flush=True)
            reply = error_message(request_id, RpcError(INTERNAL, f"internal error: {e!r}"))
        with self.lock:
            self.pending.discard(request_id)
            if request_id in self.cancelled:        # bên gọi đã huỷ: không trả lời
                self.cancelled.discard(request_id)
                return
        self.send(reply)

    def receive(self, line, pool):
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            self.send(error_message(None, RpcError(PARSE_ERROR, "Parse error")))
            return
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            self.send(error_message(None, RpcError(INVALID_REQUEST, "Invalid request")))
            return
        method, params = message.get("method"), message.get("params", {})
        if method is None:
            return                                  # một trả lời: máy chủ này không hỏi ngược
        if "id" not in message:
            if method == "notifications/cancelled" and isinstance(params, dict):
                with self.lock:
                    if isinstance(params.get("requestId"), (str, int)) and params["requestId"] in self.pending:
                        self.cancelled.add(params["requestId"])
            return
        request_id = message["id"]
        if not isinstance(method, str) or not isinstance(params, dict) or not isinstance(request_id, (str, int)):
            self.send(error_message(None, RpcError(INVALID_REQUEST, "Invalid request")))
            return
        with self.lock:
            self.pending.add(request_id)
        if method == "tools/call":                  # nhiều câu cùng lúc: máy chủ SynVec gộp được vào một lượt quét
            pool.submit(self.handle, request_id, method, params)
        else:
            self.handle(request_id, method, params)

    def run(self, lines):
        with ThreadPoolExecutor(max_workers=8) as pool:
            for line in lines:
                if line.strip():
                    self.receive(line, pool)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="synvec mcp", description="SynVec MCP server (stdio)")
    ap.add_argument("--url", default=os.environ.get("SYNVEC_URL"), help="địa chỉ máy chủ (hoặc SYNVEC_URL)")
    ap.add_argument("--key", default=os.environ.get("SYNVEC_KEY"),
                    help="khoá (nên đặt SYNVEC_KEY: tham số dòng lệnh lộ trong danh sách tiến trình)")
    ap.add_argument("--timeout", type=float, default=60.0, help="giây chờ máy chủ SynVec")
    ap.add_argument("--allow-write", action="store_true", help="thêm công cụ upsert, add_if_new, delete")
    a = ap.parse_args(argv)
    if not a.url or not a.key:
        ap.error("cần địa chỉ (--url hoặc SYNVEC_URL) và khoá (--key hoặc SYNVEC_KEY)")
    output, sys.stdout = sys.stdout.buffer, sys.stderr          # print lạc từ thư viện không được làm hỏng giao thức
    with Client(a.url, a.key, a.timeout) as client:
        McpServer(client, a.allow_write, output).run(sys.stdin.buffer)
