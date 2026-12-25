"""A local stand-in for the Vercel desk, same routes and token rules, for tests."""
import json, threading, uuid, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

class Desk:
    def __init__(self, loop_token="L" * 64, human_token="H" * 64):
        self.loop, self.human = loop_token, human_token
        self.items, self.answers, self.progress = {}, {}, []
        self.blobs, self.state_pack, self.batches = {}, None, 0
        self.bundle = None                       # what /api/code serves (the loop's self-update)
        self.lease, self.lease_ops, self.lease_gen = None, True, 0  # lease_ops False: an older desk without the lock
        desk = self

        def apply_lease(L, force, renew=False):  # same as applyLease in desk/api/_lib.js
            import re as _re
            now = time.time(); holder = str((L or {}).get("holder") or "")[:80]
            if not _re.fullmatch(r"[A-Za-z0-9_.:-]{6,80}", holder):
                return {"ok": False, "lease": desk.lease, "error": "bad holder"}
            cur = desk.lease; live = bool(cur) and cur["expires_t"] > now
            if renew:
                if int(L.get("gen") or 0) != desk.lease_gen or (live and cur["holder"] != holder):
                    return {"ok": False, "lease": cur}
                gen = desk.lease_gen
            else:
                if live and cur["holder"] != holder and not force:
                    return {"ok": False, "lease": cur}
                gen = desk.lease_gen if live and cur["holder"] == holder else desk.lease_gen + 1
            ttl = min(1440, max(5, int(L.get("ttl_min") or 180)))
            desk.lease_gen = gen
            desk.lease = dict(holder=holder, gen=gen, host=str(L.get("host") or "")[:40], run=str(L.get("run") or "")[:80],
                              expires_t=now + ttl * 60,
                              expires=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + ttl * 60)))
            return {"ok": True, "lease": desk.lease}
        self.apply_lease = apply_lease

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def role(self):
                a = self.headers.get("Authorization", "")
                t = a[7:] if a.startswith("Bearer ") else ""
                return "loop" if t == desk.loop else "human" if t == desk.human else None
            def out(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            def do_POST(self):
                r = self.role(); u = urlparse(self.path)
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if not r: return self.out(401, {"error": "token"})
                if u.path == "/api/items":
                    if r != "loop": return self.out(403, {})
                    i = time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:8]
                    if body.get("kind") == "batch":         # same as items.js: one write for many entries
                        desk.batches += 1
                        for e in body.get("entries") or []:
                            if e.get("kind") == "progress":
                                desk.progress.append(dict(id=i, **e))
                            else:
                                desk.items[time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:8]] = \
                                    dict(e, needs_answer=False)
                        lo = apply_lease(body["lease"], False, True) if desk.lease_ops and body.get("lease") else None
                        if body.get("state_pack") and not (lo and not lo["ok"]):
                            desk.state_pack = body["state_pack"]
                        for p in ([] if lo and not lo["ok"] else body.get("delete") or []):
                            desk.blobs.pop(p, None)
                        out = {"id": i, "filed": len(body.get("entries") or [])}
                        if lo: out.update(lease=lo["lease"], lease_lost=not lo["ok"])
                        return self.out(201, out)
                    if body.get("kind") == "progress":      # history only: never waits for an answer
                        desk.progress.append(dict(id=i, **body))
                        return self.out(201, {"id": i, "needs_answer": False, "handled_by": "listener"})
                    body["needs_answer"] = body.get("kind") in ("escalation", "audit")
                    desk.items[i] = body
                    return self.out(201, {"id": i, "needs_answer": body["needs_answer"]})
                if u.path == "/api/state":           # same as state.js, with addresses on this mock
                    if r != "loop": return self.out(401, {})
                    if body.get("op") == "sign":
                        return self.out(200, {"items": [dict(it, url=f"{desk.url}/blob/{it['method']}/{it['path']}")
                                                        for it in body.get("items", [])]})
                    if body.get("op") == "lease" and desk.lease_ops:
                        L = body.get("lease") or {}
                        if body.get("action") == "release":
                            mine = bool(desk.lease and desk.lease["holder"] == L.get("holder"))
                            if mine: desk.lease = None
                            return self.out(200, {"ok": True, "released": mine, "lease": desk.lease})
                        if body.get("action") == "show":
                            return self.out(200, {"ok": True, "lease": desk.lease})
                        res = apply_lease(L, bool(body.get("force")))
                        return self.out(400 if res.get("error") else 200 if res["ok"] else 409, res)
                    return self.out(400, {})
                if u.path == "/api/answers":
                    if r != "human": return self.out(403, {})
                    desk.answers[body["id"]] = dict(id=body["id"], decision=body["decision"], note=body.get("note", ""))
                    return self.out(201, desk.answers[body["id"]])
                self.out(404, {})
            def do_PUT(self):
                u = urlparse(self.path)
                if not u.path.startswith("/blob/put/"): return self.out(403, {})
                desk.blobs[u.path[len("/blob/put/"):]] = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                return self.out(200, {})
            def do_GET(self):
                r = self.role(); u = urlparse(self.path); q = parse_qs(u.query)
                if u.path.startswith("/blob/get/"):
                    b = desk.blobs.get(u.path[len("/blob/get/"):])
                    if b is None: return self.out(404, {})
                    self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers()
                    return self.wfile.write(b)
                if u.path == "/api/state":
                    return self.out(200, {"state_pack": desk.state_pack}) if r == "loop" else self.out(401, {})
                if not r: return self.out(401, {"error": "token"})
                if u.path == "/api/answers":
                    return self.out(200, {"answer": desk.answers.get(q.get("id", [""])[0])})
                if u.path == "/api/code":          # same rule as desk/api/code.js
                    if r != "loop": return self.out(401, {})
                    have = int(q.get("have", ["0"])[0] or 0)
                    b = desk.bundle
                    if not b or have >= b["manifest"]["code_version"]:
                        return self.out(200, {"up_to_date": True})
                    return self.out(200, b)
                self.out(404, {})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def waiting(self):
        return [i for i, it in self.items.items() if it["needs_answer"] and i not in self.answers]
