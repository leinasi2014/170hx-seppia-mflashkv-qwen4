package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type mockBackend struct {
	name   string
	server *httptest.Server

	mu                 sync.Mutex
	model              string
	running            bool
	waiting            int
	maxQueue           int
	hitCount           int
	lastRawBody        []byte
	lastHeaders        http.Header
	lastPath           string
	chatHandler        func(w http.ResponseWriter, r *http.Request, rawBody []byte)
	anthropicHandler   func(w http.ResponseWriter, r *http.Request, rawBody []byte)
	responsesHandler   func(w http.ResponseWriter, r *http.Request, rawBody []byte)
	countTokensHandler func(w http.ResponseWriter, r *http.Request, rawBody []byte)
	healthHandler      func(w http.ResponseWriter, r *http.Request)
	statsResponse      map[string]any
	respSeq            int
	storedResponses    map[string]map[string]any
}

func newMockBackend(name string) *mockBackend {
	mb := &mockBackend{
		name:            name,
		model:           "test-model-qwen",
		maxQueue:        4,
		storedResponses: make(map[string]map[string]any),
		statsResponse: map[string]any{
			"model": "test-model-qwen",
			"gpu":   map[string]any{"name": "MockGPU-" + name},
		},
	}
	mb.server = httptest.NewServer(http.HandlerFunc(mb.serveHTTP))
	return mb
}

func (mb *mockBackend) Close() {
	mb.server.Close()
}

func (mb *mockBackend) SetChatHandler(fn func(w http.ResponseWriter, r *http.Request, rawBody []byte)) {
	mb.mu.Lock()
	mb.chatHandler = fn
	mb.mu.Unlock()
}

func (mb *mockBackend) SetAnthropicHandler(fn func(w http.ResponseWriter, r *http.Request, rawBody []byte)) {
	mb.mu.Lock()
	mb.anthropicHandler = fn
	mb.mu.Unlock()
}

func (mb *mockBackend) SetResponsesHandler(fn func(w http.ResponseWriter, r *http.Request, rawBody []byte)) {
	mb.mu.Lock()
	mb.responsesHandler = fn
	mb.mu.Unlock()
}

func (mb *mockBackend) SetCountTokensHandler(fn func(w http.ResponseWriter, r *http.Request, rawBody []byte)) {
	mb.mu.Lock()
	mb.countTokensHandler = fn
	mb.mu.Unlock()
}

func (mb *mockBackend) LastPath() string {
	mb.mu.Lock()
	defer mb.mu.Unlock()
	return mb.lastPath
}

func (mb *mockBackend) SetHealthHandler(fn func(w http.ResponseWriter, r *http.Request)) {
	mb.mu.Lock()
	mb.healthHandler = fn
	mb.mu.Unlock()
}

func (mb *mockBackend) SetHealthLoad(running bool, waiting int) {
	mb.mu.Lock()
	mb.running = running
	mb.waiting = waiting
	mb.mu.Unlock()
}

func (mb *mockBackend) LastRawBody() []byte {
	mb.mu.Lock()
	defer mb.mu.Unlock()
	cp := make([]byte, len(mb.lastRawBody))
	copy(cp, mb.lastRawBody)
	return cp
}

func (mb *mockBackend) LastHeaders() http.Header {
	mb.mu.Lock()
	defer mb.mu.Unlock()
	return mb.lastHeaders.Clone()
}

func (mb *mockBackend) Hits() int {
	mb.mu.Lock()
	defer mb.mu.Unlock()
	return mb.hitCount
}

func (mb *mockBackend) serveHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/health":
		mb.mu.Lock()
		hfn := mb.healthHandler
		resp := map[string]any{
			"status":    "ok",
			"model":     mb.model,
			"running":   mb.running,
			"waiting":   mb.waiting,
			"max_queue": mb.maxQueue,
		}
		mb.mu.Unlock()
		if hfn != nil {
			hfn(w, r)
			return
		}
		writeJSON(w, http.StatusOK, resp)
	case "/v1/models":
		writeJSON(w, http.StatusOK, map[string]any{
			"object": "list",
			"data":   []any{map[string]any{"id": mb.model, "object": "model", "worker": mb.name}},
		})
	case "/v1/models/" + mb.model:
		writeJSON(w, http.StatusOK, map[string]any{"id": mb.model, "object": "model", "worker": mb.name})
	case "/v1/stats":
		mb.mu.Lock()
		st := mb.statsResponse
		mb.mu.Unlock()
		writeJSON(w, http.StatusOK, st)
	case "/v1/logs":
		writeJSON(w, http.StatusOK, map[string]any{"logs": []any{map[string]any{"seq": 1, "msg": "ok"}}})
	case "/", "/index.html":
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("<html>seppia-ui</html>"))
	case "/v1/chat/completions":
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		mb.mu.Lock()
		mb.hitCount++
		mb.lastRawBody = raw
		mb.lastHeaders = r.Header.Clone()
		mb.lastPath = r.URL.Path
		fn := mb.chatHandler
		mb.mu.Unlock()

		if fn != nil {
			fn(w, r, raw)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"id":      "cmpl-" + mb.name,
			"object":  "chat.completion",
			"model":   mb.model,
			"choices": []any{map[string]any{"index": 0, "message": map[string]any{"role": "assistant", "content": "ok from " + mb.name}, "finish_reason": "stop"}},
			"usage": map[string]any{
				"prompt_tokens":           1000,
				"completion_tokens":       16,
				"total_tokens":            1016,
				"prompt_cache_hit_tokens": 800,
				"prompt_tokens_details":   map[string]any{"cached_tokens": 800},
			},
		})
	case "/v1/messages", "/messages":
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		mb.mu.Lock()
		mb.hitCount++
		mb.lastRawBody = raw
		mb.lastHeaders = r.Header.Clone()
		mb.lastPath = r.URL.Path
		fn := mb.anthropicHandler
		mb.mu.Unlock()

		if fn != nil {
			fn(w, r, raw)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"id":            "msg_" + mb.name,
			"type":          "message",
			"role":          "assistant",
			"model":         mb.model,
			"content":       []any{map[string]any{"type": "text", "text": "ok from " + mb.name}},
			"stop_reason":   "end_turn",
			"stop_sequence": nil,
			"usage": map[string]any{
				"input_tokens":                200,
				"output_tokens":               24,
				"cache_creation_input_tokens": 0,
				"cache_read_input_tokens":     800,
			},
		})
	case "/v1/messages/count_tokens", "/messages/count_tokens":
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		mb.mu.Lock()
		mb.lastRawBody = raw
		mb.lastHeaders = r.Header.Clone()
		mb.lastPath = r.URL.Path
		fn := mb.countTokensHandler
		mb.mu.Unlock()
		if fn != nil {
			fn(w, r, raw)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"input_tokens": len(raw)/4 + 10, "worker": mb.name})
	case "/v1/responses/input_tokens", "/responses/input_tokens":
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		mb.mu.Lock()
		mb.lastRawBody = raw
		mb.lastHeaders = r.Header.Clone()
		mb.lastPath = r.URL.Path
		fn := mb.countTokensHandler
		mb.mu.Unlock()
		if fn != nil {
			fn(w, r, raw)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"object": "response.input_tokens", "input_tokens": len(raw)/4 + 12, "worker": mb.name})
	case "/v1/responses", "/responses":
		raw, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		mb.mu.Lock()
		mb.hitCount++
		mb.lastRawBody = raw
		mb.lastHeaders = r.Header.Clone()
		mb.lastPath = r.URL.Path
		fn := mb.responsesHandler
		mb.mu.Unlock()

		if fn != nil {
			fn(w, r, raw)
			return
		}
		var reqObj map[string]any
		_ = json.Unmarshal(raw, &reqObj)
		if prevID, ok := reqObj["previous_response_id"].(string); ok && prevID != "" {
			mb.mu.Lock()
			_, exists := mb.storedResponses[prevID]
			mb.mu.Unlock()
			if !exists {
				writeOpenAIError(w, http.StatusNotFound, "previous_response_id not found on "+mb.name+": "+prevID)
				return
			}
		}
		mb.mu.Lock()
		mb.respSeq++
		respID := fmt.Sprintf("resp_%s_%d", mb.name, mb.respSeq)
		respObj := map[string]any{
			"id":     respID,
			"object": "response",
			"status": "completed",
			"model":  mb.model,
			"worker": mb.name,
			"output": []any{map[string]any{
				"id":     "msg_" + respID,
				"type":   "message",
				"role":   "assistant",
				"status": "completed",
				"content": []any{map[string]any{
					"type": "output_text",
					"text": "ok from " + mb.name,
				}},
			}},
			"usage": map[string]any{
				"input_tokens":         1200,
				"input_tokens_details": map[string]any{"cached_tokens": 900},
				"output_tokens":        30,
				"total_tokens":         1230,
			},
		}
		store := true
		if sv, ok := reqObj["store"].(bool); ok {
			store = sv
		}
		if store {
			mb.storedResponses[respID] = respObj
		}
		mb.mu.Unlock()
		writeJSON(w, http.StatusOK, respObj)
	default:
		if respID, ok := extractResponseID(normalizePath(r.URL.Path)); ok {
			mb.mu.Lock()
			mb.lastPath = r.URL.Path
			switch r.Method {
			case http.MethodGet:
				obj, exists := mb.storedResponses[respID]
				mb.mu.Unlock()
				if !exists {
					writeOpenAIError(w, http.StatusNotFound, "response not found on "+mb.name)
					return
				}
				writeJSON(w, http.StatusOK, obj)
				return
			case http.MethodDelete:
				_, exists := mb.storedResponses[respID]
				delete(mb.storedResponses, respID)
				mb.mu.Unlock()
				if !exists {
					writeOpenAIError(w, http.StatusNotFound, "response not found on "+mb.name)
					return
				}
				writeJSON(w, http.StatusOK, map[string]any{"id": respID, "object": "response", "deleted": true})
				return
			default:
				mb.mu.Unlock()
			}
		}
		http.NotFound(w, r)
	}
}

type testCluster struct {
	backends []*mockBackend
	router   *Router
	proxy    *Proxy
	server   *httptest.Server
}

func newTestCluster(t *testing.T, modifyCfg func(*Config)) *testCluster {
	t.Helper()
	b0 := newMockBackend("gpu0")
	b1 := newMockBackend("gpu1")
	b2 := newMockBackend("gpu2")
	backends := []*mockBackend{b0, b1, b2}

	cfg := DefaultConfig()
	cfg.HealthInterval = 50 * time.Millisecond
	cfg.Backends = []BackendConfig{
		{Name: "gpu0", URL: b0.server.URL},
		{Name: "gpu1", URL: b1.server.URL},
		{Name: "gpu2", URL: b2.server.URL},
	}
	if modifyCfg != nil {
		modifyCfg(&cfg)
	}

	router, err := NewRouter(cfg, nil)
	if err != nil {
		t.Fatalf("NewRouter: %v", err)
	}
	probeCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	router.ProbeAll(probeCtx)
	cancel()

	proxy := NewProxy(router, cfg, nil)
	srv := httptest.NewServer(proxy)

	tc := &testCluster{
		backends: backends,
		router:   router,
		proxy:    proxy,
		server:   srv,
	}
	t.Cleanup(func() {
		srv.Close()
		proxy.CloseIdleConnections()
		_ = router.Close()
		for _, b := range backends {
			b.Close()
		}
	})
	return tc
}

func waitUntil(t *testing.T, timeout time.Duration, desc string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for: %s", desc)
}

func buildChatBody(t *testing.T, msgs []map[string]any, tools any, extra map[string]any) []byte {
	t.Helper()
	m := map[string]any{
		"model":    "test-model-qwen",
		"messages": msgs,
	}
	if tools != nil {
		m["tools"] = tools
	}
	for k, v := range extra {
		m[k] = v
	}
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("marshal chat body: %v", err)
	}
	return b
}

func postChat(t *testing.T, baseURL string, body []byte, headers map[string]string) (int, http.Header, []byte) {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, baseURL+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("Do: %v", err)
	}
	defer resp.Body.Close()
	out, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("ReadAll: %v", err)
	}
	return resp.StatusCode, resp.Header, out
}

func sharedSystemTools() ([]map[string]any, []map[string]any) {
	sysPrompt := "You are an autonomous coding agent. " + strings.Repeat("RULE-SHARED-CONTEXT ", 300)
	tools := []map[string]any{
		{
			"type": "function",
			"function": map[string]any{
				"name":        "run_shell",
				"description": "Execute a shell command in the workspace",
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"cmd": map[string]any{"type": "string"},
					},
					"required": []string{"cmd"},
				},
			},
		},
	}
	msgs := []map[string]any{
		{"role": "system", "content": sysPrompt},
	}
	return msgs, tools
}

func TestPrefixFingerprintingAntiCollisionAndCanonicalization(t *testing.T) {
	sysMsgs, tools := sharedSystemTools()

	// 1. Two sessions sharing identical system + developer + tools must have zero hash overlap.
	bA := buildChatBody(t, append(append([]map[string]any{}, sysMsgs...),
		map[string]any{"role": "developer", "content": "shared dev instructions"},
		map[string]any{"role": "user", "content": "Solve alpha bug"},
	), tools, nil)
	bB := buildChatBody(t, append(append([]map[string]any{}, sysMsgs...),
		map[string]any{"role": "developer", "content": "shared dev instructions"},
		map[string]any{"role": "user", "content": "Solve beta bug"},
	), tools, nil)

	fpA := FingerprintRequest(bA, "")
	fpB := FingerprintRequest(bB, "")
	if fpA.MinPrefixIdx != 2 || fpB.MinPrefixIdx != 2 {
		t.Fatalf("expected MinPrefixIdx=2, got A=%d B=%d", fpA.MinPrefixIdx, fpB.MinPrefixIdx)
	}
	if len(fpA.Prefixes) != 1 || len(fpB.Prefixes) != 1 {
		t.Fatalf("expected 1 distinguishing prefix each, got A=%d B=%d", len(fpA.Prefixes), len(fpB.Prefixes))
	}
	if fpA.RootHash() == fpB.RootHash() {
		t.Fatalf("collision on shared system prompt: %s", fpA.RootHash())
	}

	// 2. Multi-turn growth preserves exact earlier prefix hash.
	bA2 := buildChatBody(t, append(append([]map[string]any{}, sysMsgs...),
		map[string]any{"role": "developer", "content": "shared dev instructions"},
		map[string]any{"role": "user", "content": "Solve alpha bug"},
		map[string]any{"role": "assistant", "content": "Looking into alpha."},
		map[string]any{"role": "user", "content": "Now fix tests too."},
	), tools, nil)
	fpA2 := FingerprintRequest(bA2, "")
	if len(fpA2.Prefixes) != 3 {
		t.Fatalf("expected 3 prefixes on turn 2, got %d", len(fpA2.Prefixes))
	}
	if fpA2.Prefixes[0].Hash != fpA.Prefixes[0].Hash {
		t.Fatalf("turn 2 root hash mismatch: got %s want %s", fpA2.Prefixes[0].Hash, fpA.Prefixes[0].Hash)
	}

	// 3. Canonicalization: different JSON key ordering, spacing, and whitespace empty tools.
	raw1 := []byte(`{"tools":[{"type":"function","function":{"b":2,"a":1}}],"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"}]}`)
	raw2 := []byte(`{ "tools" : [ { "function" : { "a" : 1 , "b" : 2 } , "type" : "function" } ] , "messages" : [ {"role":"system","content":"S"}, {"role":"user","content":"U"} ] }`)
	if FingerprintRequest(raw1, "").RootHash() != FingerprintRequest(raw2, "").RootHash() {
		t.Fatalf("canonicalized tools hash mismatch")
	}
	rawNoTools := []byte(`{"messages":[{"role":"user","content":"hello"}]}`)
	rawSpaceEmptyTools := []byte(`{"tools": [   ],"messages":[{"role":"user","content":"hello"}]}`)
	if FingerprintRequest(rawNoTools, "").RootHash() != FingerprintRequest(rawSpaceEmptyTools, "").RootHash() {
		t.Fatalf("whitespace-padded empty tools array should match omitted tools")
	}

	// 4. prompt_cache_key and X-Session-ID isolate otherwise identical prompts.
	fpSid1 := FingerprintRequest(raw1, "sess-1")
	fpSid2 := FingerprintRequest(raw1, "sess-2")
	if fpSid1.RootHash() == fpSid2.RootHash() {
		t.Fatalf("expected X-Session-ID to isolate hashes")
	}

	// 5. All-system messages fall back to len(messages)-1.
	allSys := buildChatBody(t, []map[string]any{
		{"role": "system", "content": "sys1"},
		{"role": "developer", "content": "dev2"},
	}, nil, nil)
	fpSys := FingerprintRequest(allSys, "")
	if fpSys.MinPrefixIdx != 1 || len(fpSys.Prefixes) != 1 {
		t.Fatalf("expected fallback MinPrefixIdx=1 len=1, got idx=%d len=%d", fpSys.MinPrefixIdx, len(fpSys.Prefixes))
	}

	// 6. Multimodal images add 2000 tokens each, differentiate hashes, and do NOT duplicate giant base64 on heap!
	imgDataA := "data:image/png;base64," + strings.Repeat("QUFB", 500000) // ~2 MiB base64
	imgDataB := "data:image/png;base64," + strings.Repeat("QkJC", 500000)
	mmA := buildChatBody(t, []map[string]any{
		{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "describe this"},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": imgDataA}},
		}},
	}, nil, nil)
	mmB := buildChatBody(t, []map[string]any{
		{"role": "user", "content": []any{
			map[string]any{"type": "text", "text": "describe this"},
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": imgDataB}},
		}},
	}, nil, nil)

	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	fpMmA := FingerprintRequest(mmA, "")
	runtime.ReadMemStats(&after)
	allocDelta := after.TotalAlloc - before.TotalAlloc
	if allocDelta > 512*1024 {
		t.Fatalf("zero-copy prefix scanner allocated too much on 2 MiB base64 image: %d bytes", allocDelta)
	}

	fpMmB := FingerprintRequest(mmB, "")
	if fpMmA.RootHash() == fpMmB.RootHash() {
		t.Fatalf("different base64 images produced identical hash")
	}
	if fpMmA.TotalEstTokens < 2000 || fpMmA.TotalEstTokens > 2100 {
		t.Fatalf("expected ~2004 est tokens for 1 image + short text, got %d", fpMmA.TotalEstTokens)
	}
}

func TestInvariant1And2_ThreeSessionsSpreadAndStayPinnedVRAMHot(t *testing.T) {
	tc := newTestCluster(t, nil)
	sysMsgs, tools := sharedSystemTools()

	sessions := [][]map[string]any{
		append(append([]map[string]any{}, sysMsgs...), map[string]any{"role": "user", "content": "Session 0 task: " + strings.Repeat("alpha ", 100)}),
		append(append([]map[string]any{}, sysMsgs...), map[string]any{"role": "user", "content": "Session 1 task: " + strings.Repeat("bravo ", 100)}),
		append(append([]map[string]any{}, sysMsgs...), map[string]any{"role": "user", "content": "Session 2 task: " + strings.Repeat("charlie ", 100)}),
	}

	assigned := make([]string, 3)
	seenWorkers := make(map[string]bool)

	for i := 0; i < 3; i++ {
		code, hdr, _ := postChat(t, tc.server.URL, buildChatBody(t, sessions[i], tools, nil), nil)
		if code != http.StatusOK {
			t.Fatalf("session %d turn 1 status=%d", i, code)
		}
		wk := hdr.Get("X-Seppia-Worker")
		rt := hdr.Get("X-Seppia-Route")
		if rt != string(RouteIdleLRU) {
			t.Fatalf("session %d turn 1 expected route=idle_lru, got %q", i, rt)
		}
		if seenWorkers[wk] {
			t.Fatalf("session %d collided onto already-used worker %q", i, wk)
		}
		seenWorkers[wk] = true
		assigned[i] = wk
	}

	for turn := 2; turn <= 5; turn++ {
		for i := 0; i < 3; i++ {
			sessions[i] = append(sessions[i],
				map[string]any{"role": "assistant", "content": fmt.Sprintf("reply %d for session %d", turn-1, i)},
				map[string]any{"role": "user", "content": fmt.Sprintf("followup %d for session %d", turn, i)},
			)
			code, hdr, _ := postChat(t, tc.server.URL, buildChatBody(t, sessions[i], tools, nil), nil)
			if code != http.StatusOK {
				t.Fatalf("session %d turn %d status=%d", i, turn, code)
			}
			wk := hdr.Get("X-Seppia-Worker")
			rt := hdr.Get("X-Seppia-Route")
			if wk != assigned[i] {
				t.Fatalf("session %d turn %d misrouted: got %s want %s (route=%s)", i, turn, wk, assigned[i], rt)
			}
			if rt != string(RouteVRAMHot) {
				t.Fatalf("session %d turn %d expected route=vram_hot, got %s", i, turn, rt)
			}
		}
	}

	tel := tc.router.TelemetrySnapshot()
	if tel.TotalRequests != 15 {
		t.Fatalf("expected 15 total requests, got %d", tel.TotalRequests)
	}
	if tel.Routes[RouteIdleLRU] != 3 || tel.Routes[RouteVRAMHot] != 12 {
		t.Fatalf("unexpected route counts: %+v", tel.Routes)
	}
	if tel.PromptTokensTotal != 15000 || tel.CachedTokensTotal != 12000 {
		t.Fatalf("unexpected usage totals: prompt=%d cached=%d", tel.PromptTokensTotal, tel.CachedTokensTotal)
	}
}

func TestInvariant3_Session4EvictsLRUAndReturnsToSSDParked(t *testing.T) {
	tc := newTestCluster(t, nil)
	sysMsgs, tools := sharedSystemTools()

	makeSession := func(tag string) []map[string]any {
		return append(append([]map[string]any{}, sysMsgs...),
			map[string]any{"role": "user", "content": tag + " " + strings.Repeat("payload-data ", 400)},
		)
	}

	s1 := makeSession("session-one")
	s2 := makeSession("session-two")
	s3 := makeSession("session-three")
	s4 := makeSession("session-four")

	_, h1, _ := postChat(t, tc.server.URL, buildChatBody(t, s1, tools, nil), nil)
	_, h2, _ := postChat(t, tc.server.URL, buildChatBody(t, s2, tools, nil), nil)
	_, h3, _ := postChat(t, tc.server.URL, buildChatBody(t, s3, tools, nil), nil)
	if h1.Get("X-Seppia-Worker") != "gpu0" || h2.Get("X-Seppia-Worker") != "gpu1" || h3.Get("X-Seppia-Worker") != "gpu2" {
		t.Fatalf("unexpected initial placement: %s, %s, %s", h1.Get("X-Seppia-Worker"), h2.Get("X-Seppia-Worker"), h3.Get("X-Seppia-Worker"))
	}

	_, h4, _ := postChat(t, tc.server.URL, buildChatBody(t, s4, tools, nil), nil)
	if h4.Get("X-Seppia-Worker") != "gpu0" || h4.Get("X-Seppia-Route") != string(RouteIdleLRU) {
		t.Fatalf("session 4 expected gpu0/idle_lru, got %s/%s", h4.Get("X-Seppia-Worker"), h4.Get("X-Seppia-Route"))
	}

	s2Turn2 := append(append([]map[string]any{}, s2...), map[string]any{"role": "assistant", "content": "ok"}, map[string]any{"role": "user", "content": "next"})
	_, h2b, _ := postChat(t, tc.server.URL, buildChatBody(t, s2Turn2, tools, nil), nil)
	if h2b.Get("X-Seppia-Worker") != "gpu1" || h2b.Get("X-Seppia-Route") != string(RouteVRAMHot) {
		t.Fatalf("session 2 should stay vram_hot on gpu1, got %s/%s", h2b.Get("X-Seppia-Worker"), h2b.Get("X-Seppia-Route"))
	}

	s1Turn2 := append(append([]map[string]any{}, s1...), map[string]any{"role": "assistant", "content": "a1"}, map[string]any{"role": "user", "content": "back again"})
	_, h1b, _ := postChat(t, tc.server.URL, buildChatBody(t, s1Turn2, tools, nil), nil)
	if h1b.Get("X-Seppia-Worker") != "gpu0" || h1b.Get("X-Seppia-Route") != string(RouteSSDParked) {
		t.Fatalf("session 1 return expected gpu0/ssd_parked, got %s/%s", h1b.Get("X-Seppia-Worker"), h1b.Get("X-Seppia-Route"))
	}

	s4Turn2 := append(append([]map[string]any{}, s4...), map[string]any{"role": "assistant", "content": "a4"}, map[string]any{"role": "user", "content": "s4 returns"})
	_, h4b, _ := postChat(t, tc.server.URL, buildChatBody(t, s4Turn2, tools, nil), nil)
	if h4b.Get("X-Seppia-Worker") != "gpu0" || h4b.Get("X-Seppia-Route") != string(RouteSSDParked) {
		t.Fatalf("session 4 return expected gpu0/ssd_parked, got %s/%s", h4b.Get("X-Seppia-Worker"), h4b.Get("X-Seppia-Route"))
	}
}

func TestInvariant4_BusyAffinityShortSpillLongWaitAndMaxQueue(t *testing.T) {
	tc := newTestCluster(t, func(cfg *Config) {
		cfg.ShortSpillTokens = 8192
		cfg.LongAffinityTokens = 16384
		cfg.MaxAffinityQueue = 2
	})

	// --- Part A: Short prompt (<8K) spills immediately when affinity GPU is busy ---
	shortMsg := []map[string]any{
		{"role": "system", "content": "short system"},
		{"role": "user", "content": "short task " + strings.Repeat("x", 800)},
	}
	_, hInit, _ := postChat(t, tc.server.URL, buildChatBody(t, shortMsg, nil, nil), nil)
	if hInit.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected short session on gpu0, got %s", hInit.Get("X-Seppia-Worker"))
	}

	gpu0Entered := make(chan struct{}, 4)
	gpu0Release := make(chan struct{})
	tc.backends[0].SetChatHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
		gpu0Entered <- struct{}{}
		select {
		case <-gpu0Release:
		case <-r.Context().Done():
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"id": "ok", "choices": []any{}})
	})

	shortTurn2 := append(append([]map[string]any{}, shortMsg...), map[string]any{"role": "assistant", "content": "r1"}, map[string]any{"role": "user", "content": "t2"})
	doneA1 := make(chan http.Header, 1)
	go func() {
		_, hdr, _ := postChat(t, tc.server.URL, buildChatBody(t, shortTurn2, nil, nil), nil)
		doneA1 <- hdr
	}()
	<-gpu0Entered

	shortTurn2b := append(append([]map[string]any{}, shortMsg...), map[string]any{"role": "assistant", "content": "r1"}, map[string]any{"role": "user", "content": "t2b"})
	_, hSpillShort, _ := postChat(t, tc.server.URL, buildChatBody(t, shortTurn2b, nil, nil), nil)
	if hSpillShort.Get("X-Seppia-Worker") == "gpu0" || hSpillShort.Get("X-Seppia-Route") != string(RouteSpillShort) {
		t.Fatalf("expected spill_short off gpu0, got %s/%s", hSpillShort.Get("X-Seppia-Worker"), hSpillShort.Get("X-Seppia-Route"))
	}

	close(gpu0Release)
	hA1 := <-doneA1
	if hA1.Get("X-Seppia-Worker") != "gpu0" || hA1.Get("X-Seppia-Route") != string(RouteVRAMHot) {
		t.Fatalf("expected A1 gpu0/vram_hot, got %s/%s", hA1.Get("X-Seppia-Worker"), hA1.Get("X-Seppia-Route"))
	}
	tc.backends[0].SetChatHandler(nil)

	// --- Part B: Long prompt (>=16K) waits on busy VRAM-hot GPU until max-affinity-queue=2 triggers spill_busy ---
	longPayload := strings.Repeat("long-context-token-block-", 3200) // ~20K est tokens
	longMsg := []map[string]any{
		{"role": "system", "content": "sys"},
		{"role": "user", "content": longPayload},
	}
	_, hLongInit, _ := postChat(t, tc.server.URL, buildChatBody(t, longMsg, nil, nil), nil)
	longGPUName := hLongInit.Get("X-Seppia-Worker")
	var longBackend *mockBackend
	for _, b := range tc.backends {
		if b.name == longGPUName {
			longBackend = b
		}
	}

	longEntered := make(chan struct{}, 4)
	longRelease := make(chan struct{})
	longBackend.SetChatHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
		longEntered <- struct{}{}
		select {
		case <-longRelease:
		case <-r.Context().Done():
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"id": "ok-long", "choices": []any{}})
	})

	longTurn2 := append(append([]map[string]any{}, longMsg...), map[string]any{"role": "assistant", "content": "r1"}, map[string]any{"role": "user", "content": "step 2"})
	doneL1 := make(chan http.Header, 1)
	go func() {
		_, hdr, _ := postChat(t, tc.server.URL, buildChatBody(t, longTurn2, nil, nil), nil)
		doneL1 <- hdr
	}()
	<-longEntered

	longTurn2b := append(append([]map[string]any{}, longMsg...), map[string]any{"role": "assistant", "content": "r1"}, map[string]any{"role": "user", "content": "step 2b"})
	doneL2 := make(chan http.Header, 1)
	go func() {
		_, hdr, _ := postChat(t, tc.server.URL, buildChatBody(t, longTurn2b, nil, nil), nil)
		doneL2 <- hdr
	}()
	<-longEntered

	// 3rd request on same long session (inFlight=2 >= maxAffinityQueue=2) while another GPU is idle -> spill_busy!
	longTurn2c := append(append([]map[string]any{}, longMsg...), map[string]any{"role": "assistant", "content": "r1"}, map[string]any{"role": "user", "content": "step 2c"})
	_, hL3, _ := postChat(t, tc.server.URL, buildChatBody(t, longTurn2c, nil, nil), nil)
	if hL3.Get("X-Seppia-Worker") == longGPUName || hL3.Get("X-Seppia-Route") != string(RouteSpillBusy) {
		t.Fatalf("expected spill_busy off %s, got %s/%s", longGPUName, hL3.Get("X-Seppia-Worker"), hL3.Get("X-Seppia-Route"))
	}

	close(longRelease)
	hL1 := <-doneL1
	hL2 := <-doneL2
	if hL1.Get("X-Seppia-Worker") != longGPUName || hL1.Get("X-Seppia-Route") != string(RouteVRAMHot) {
		t.Fatalf("expected L1 %s/vram_hot, got %s/%s", longGPUName, hL1.Get("X-Seppia-Worker"), hL1.Get("X-Seppia-Route"))
	}
	if hL2.Get("X-Seppia-Worker") != longGPUName || hL2.Get("X-Seppia-Route") != string(RouteVRAMHotWait) {
		t.Fatalf("expected L2 %s/vram_hot_wait, got %s/%s", longGPUName, hL2.Get("X-Seppia-Worker"), hL2.Get("X-Seppia-Route"))
	}

	// --- Part C (P1-3): When ALL GPUs are busy and the ONLY GPU holding a session is at
	// MaxAffinityQueue=2 (others at load=1), a 3rd request for that session must fall back to
	// least_loaded instead of piling onto the overloaded GPU; same for a short busy prompt. ---
	tcC := newTestCluster(t, func(cfg *Config) {
		cfg.ShortSpillTokens = 8192
		cfg.LongAffinityTokens = 16384
		cfg.MaxAffinityQueue = 2
	})
	longOnly0 := []map[string]any{
		{"role": "system", "content": "sys"},
		{"role": "user", "content": "only-on-gpu0-" + strings.Repeat("token-block-", 6500)}, // ~20K est tokens
	}
	_, hC0, _ := postChat(t, tcC.server.URL, buildChatBody(t, longOnly0, nil, nil), nil)
	if hC0.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected longOnly0 on gpu0, got %s", hC0.Get("X-Seppia-Worker"))
	}

	cEntered := make([]chan struct{}, 3)
	cRelease := make([]chan struct{}, 3)
	for i := 0; i < 3; i++ {
		idx := i
		cEntered[idx] = make(chan struct{}, 4)
		cRelease[idx] = make(chan struct{})
		tcC.backends[idx].SetChatHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
			cEntered[idx] <- struct{}{}
			select {
			case <-cRelease[idx]:
			case <-r.Context().Done():
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{"id": "ok-c", "choices": []any{}})
		})
	}

	var cWg sync.WaitGroup
	// Occupy gpu0 with 2 requests (load == MaxAffinityQueue=2), gpu1 with 1, gpu2 with 1.
	for i := 0; i < 2; i++ {
		n := i
		cWg.Add(1)
		go func() {
			defer cWg.Done()
			m := append(append([]map[string]any{}, longOnly0...), map[string]any{"role": "assistant", "content": "a"}, map[string]any{"role": "user", "content": fmt.Sprintf("q%d", n)})
			postChat(t, tcC.server.URL, buildChatBody(t, m, nil, nil), nil)
		}()
		<-cEntered[0]
	}
	for i := 1; i <= 2; i++ {
		idx := i
		cWg.Add(1)
		go func() {
			defer cWg.Done()
			postChat(t, tcC.server.URL, buildChatBody(t, []map[string]any{{"role": "user", "content": fmt.Sprintf("busy-other-%d", idx)}}, nil, nil), nil)
		}()
		<-cEntered[idx]
	}

	// Now all 3 GPUs are busy: gpu0 load=2 (at MaxAffinityQueue), gpu1 load=1, gpu2 load=1.
	// 3rd request for longOnly0 must route to gpu1/gpu2 with least_loaded (NOT pile onto gpu0!).
	doneC3 := make(chan http.Header, 1)
	cWg.Add(1)
	go func() {
		defer cWg.Done()
		m := append(append([]map[string]any{}, longOnly0...), map[string]any{"role": "assistant", "content": "a"}, map[string]any{"role": "user", "content": "overflow-3"})
		_, hdr, _ := postChat(t, tcC.server.URL, buildChatBody(t, m, nil, nil), nil)
		doneC3 <- hdr
	}()
	select {
	case <-cEntered[1]:
	case <-cEntered[2]:
	case <-time.After(2 * time.Second):
		t.Fatalf("expected overflow request to enter gpu1 or gpu2")
	}

	for i := 0; i < 3; i++ {
		close(cRelease[i])
	}
	cWg.Wait()
	hC3 := <-doneC3
	if hC3.Get("X-Seppia-Worker") == "gpu0" || hC3.Get("X-Seppia-Route") != string(RouteLeastLoaded) {
		t.Fatalf("expected least_loaded off overloaded gpu0, got %s/%s", hC3.Get("X-Seppia-Worker"), hC3.Get("X-Seppia-Route"))
	}
}

func TestInvariant5_SSEZeroBufferingAndClientAbortPropagation(t *testing.T) {
	tc := newTestCluster(t, nil)

	// --- Part A: Zero-buffering SSE chunk delivery ---
	allowChunk2 := make(chan struct{})
	tc.backends[0].SetChatHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		fl := w.(http.Flusher)

		_, _ = io.WriteString(w, "data: {\"id\":\"s1\",\"choices\":[{\"delta\":{\"content\":\"hello \"}}]}\n\n")
		fl.Flush()

		select {
		case <-allowChunk2:
		case <-r.Context().Done():
			return
		}

		_, _ = io.WriteString(w, "data: {\"id\":\"s1\",\"choices\":[{\"delta\":{\"content\":\"world\"}}]}\n\n")
		fl.Flush()
		_, _ = io.WriteString(w, "data: {\"id\":\"s1\",\"choices\":[],\"usage\":{\"prompt_tokens\":4321,\"completion_tokens\":2,\"prompt_cache_hit_tokens\":4000}}\n\n")
		fl.Flush()
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		fl.Flush()
	})

	body := buildChatBody(t, []map[string]any{{"role": "user", "content": "stream test"}}, nil, map[string]any{"stream": true})
	req, _ := http.NewRequest(http.MethodPost, tc.server.URL+"/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("SSE Do: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("SSE status=%d", resp.StatusCode)
	}

	reader := bufio.NewReader(resp.Body)
	chunk1Ch := make(chan string, 1)
	go func() {
		line, _ := reader.ReadString('\n')
		chunk1Ch <- line
	}()

	select {
	case line := <-chunk1Ch:
		if !strings.Contains(line, `"hello "`) {
			t.Fatalf("unexpected chunk 1: %q", line)
		}
	case <-time.After(2 * time.Second):
		t.Fatalf("SSE chunk 1 was buffered and did not arrive before upstream finished!")
	}

	close(allowChunk2)
	rest, err := io.ReadAll(reader)
	resp.Body.Close()
	if err != nil {
		t.Fatalf("read remaining SSE: %v", err)
	}
	if !strings.Contains(string(rest), `"world"`) || !strings.Contains(string(rest), `[DONE]`) {
		t.Fatalf("missing expected SSE tail: %q", string(rest))
	}

	waitUntil(t, time.Second, "SSE usage telemetry and in_flight release", func() bool {
		tel := tc.router.TelemetrySnapshot()
		return tel.PromptTokensTotal == 4321 && tel.CachedTokensTotal == 4000 && tel.Workers["gpu0"].InFlight == 0
	})

	// --- Part B: Client abort immediately propagates to upstream r.Context().Done() ---
	upstreamCancelled := make(chan struct{}, 1)
	tc.backends[0].SetChatHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl := w.(http.Flusher)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"start\"}}]}\n\n")
		fl.Flush()
		<-r.Context().Done()
		upstreamCancelled <- struct{}{}
	})

	ctx, cancel := context.WithCancel(context.Background())
	req2, _ := http.NewRequestWithContext(ctx, http.MethodPost, tc.server.URL+"/v1/chat/completions", bytes.NewReader(body))
	req2.Header.Set("Content-Type", "application/json")
	resp2, err := http.DefaultClient.Do(req2)
	if err != nil {
		t.Fatalf("SSE abort test Do: %v", err)
	}
	r2 := bufio.NewReader(resp2.Body)
	line, err := r2.ReadString('\n')
	if err != nil || !strings.Contains(line, `"start"`) {
		t.Fatalf("expected initial chunk, got err=%v line=%q", err, line)
	}

	cancel()
	resp2.Body.Close()

	select {
	case <-upstreamCancelled:
	case <-time.After(2 * time.Second):
		t.Fatalf("upstream context was not cancelled after client disconnect")
	}

	waitUntil(t, 2*time.Second, "client_cancels >= 1 and in_flight == 0", func() bool {
		tel := tc.router.TelemetrySnapshot()
		return tel.ClientCancels >= 1 && tel.Workers["gpu0"].InFlight == 0
	})
}

func TestInvariant6_MultimodalLargeJSONForwardedVerbatim(t *testing.T) {
	tc := newTestCluster(t, func(cfg *Config) {
		cfg.MaxBodyMB = 2
	})

	b64 := strings.Repeat("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ", 4000)
	rawPayload := []byte(`{
  "reasoning_effort":  "high",
  "top_k": 40,
  "min_p": 0.05,
  "model": "test-model-qwen",
  "custom_extra_field": {"nested": [3, 1, 2]},
  "messages": [
    {"role": "system", "content": "You analyze screenshots."},
    {"role": "user", "content": [
      {"type": "text", "text": "Inspect this image carefully"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,` + b64 + `", "detail": "high"}}
    ]}
  ]
}`)

	code, hdr, _ := postChat(t, tc.server.URL, rawPayload, map[string]string{
		"Expect":       "100-continue",
		"Connection":   "X-Custom-Hop",
		"X-Custom-Hop": "should-be-stripped",
		"X-Keep-Me":    "kept",
	})
	if code != http.StatusOK {
		t.Fatalf("multimodal status=%d", code)
	}
	wk := hdr.Get("X-Seppia-Worker")
	var got []byte
	var gotHdr http.Header
	for _, b := range tc.backends {
		if b.name == wk {
			got = b.LastRawBody()
			gotHdr = b.LastHeaders()
		}
	}
	if !bytes.Equal(got, rawPayload) {
		t.Fatalf("forwarded body was modified! len(got)=%d len(want)=%d", len(got), len(rawPayload))
	}
	if gotHdr.Get("Expect") != "" {
		t.Fatalf("Expect header was not stripped: %q", gotHdr.Get("Expect"))
	}
	if gotHdr.Get("X-Custom-Hop") != "" {
		t.Fatalf("dynamic Connection hop-by-hop header was not stripped")
	}
	if gotHdr.Get("X-Keep-Me") != "kept" {
		t.Fatalf("non-hop header X-Keep-Me was dropped")
	}

	// Exceeding --max-body-mb (2 MiB) returns HTTP 413 fail-fast.
	tooBig := bytes.Repeat([]byte("a"), 2*1024*1024+16)
	code413, _, _ := postChat(t, tc.server.URL, tooBig, nil)
	if code413 != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413 for oversized body, got %d", code413)
	}
}

func TestInvariant7_Failover503RecoveryAndAggregatedEndpoints(t *testing.T) {
	tc := newTestCluster(t, nil)

	// --- Subtest A: 503 queue-full failover across healthy workers (P1-3) ---
	tc.backends[0].SetChatHandler(func(w http.ResponseWriter, _ *http.Request, _ []byte) {
		w.Header().Set("Retry-After", "1")
		writeOpenAIError(w, http.StatusServiceUnavailable, "server busy: request queue is full")
	})
	code503Retry, hdr503Retry, _ := postChat(t, tc.server.URL, buildChatBody(t, []map[string]any{
		{"role": "user", "content": "503 failover test"},
	}, nil, nil), nil)
	if code503Retry != http.StatusOK {
		t.Fatalf("expected 503 failover to succeed on gpu1, got %d", code503Retry)
	}
	if hdr503Retry.Get("X-Seppia-Worker") != "gpu1" || hdr503Retry.Get("X-Seppia-Route") != string(RouteFailover) {
		t.Fatalf("expected gpu1/failover after gpu0 503, got %s/%s", hdr503Retry.Get("X-Seppia-Worker"), hdr503Retry.Get("X-Seppia-Route"))
	}
	if !tc.router.HealthSnapshot().Workers[0].Healthy {
		t.Fatalf("gpu0 should remain healthy after 503 queue-full")
	}

	// All 3 workers returning 503 passes through 503 cleanly without marking workers dead.
	for i := 0; i < 3; i++ {
		tc.backends[i].SetChatHandler(func(w http.ResponseWriter, _ *http.Request, _ []byte) {
			writeOpenAIError(w, http.StatusServiceUnavailable, "all queues full")
		})
	}
	codeAll503, _, _ := postChat(t, tc.server.URL, buildChatBody(t, []map[string]any{
		{"role": "user", "content": "all 503 test"},
	}, nil, nil), nil)
	if codeAll503 != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 when all workers return 503, got %d", codeAll503)
	}
	if tc.router.HealthSnapshot().HealthyWorkers != 3 {
		t.Fatalf("503 responses must keep all 3 workers healthy, got %d", tc.router.HealthSnapshot().HealthyWorkers)
	}

	// --- Subtest B: Fresh cluster with 2 of 3 backends dead -> fails over through both gpu0 & gpu1 to gpu2! ---
	tcDead := newTestCluster(t, nil)
	tcDead.backends[0].Close()
	tcDead.backends[1].Close()

	body := buildChatBody(t, []map[string]any{
		{"role": "user", "content": "request when gpu0 and gpu1 died"},
	}, nil, nil)
	code, hdr, _ := postChat(t, tcDead.server.URL, body, nil)
	if code != http.StatusOK {
		t.Fatalf("2-of-3 failover expected 200, got %d", code)
	}
	if hdr.Get("X-Seppia-Worker") != "gpu2" || hdr.Get("X-Seppia-Route") != string(RouteFailover) {
		t.Fatalf("expected gpu2/failover, got %s/%s", hdr.Get("X-Seppia-Worker"), hdr.Get("X-Seppia-Route"))
	}

	// Verify GET /health returns 200 with 1 healthy / 3 total workers and unhealthy workers show running=false, waiting=0.
	resp, err := http.Get(tcDead.server.URL + "/health")
	if err != nil {
		t.Fatalf("GET /health: %v", err)
	}
	var health AggregatedHealth
	if err := json.NewDecoder(resp.Body).Decode(&health); err != nil {
		t.Fatalf("decode /health: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || health.HealthyWorkers != 1 || health.TotalWorkers != 3 {
		t.Fatalf("unexpected /health payload: status=%d %+v", resp.StatusCode, health)
	}
	if health.Workers[0].Healthy || health.Workers[0].Running || health.Workers[0].Waiting != 0 {
		t.Fatalf("unhealthy worker should report running=false waiting=0: %+v", health.Workers[0])
	}

	// Verify GET /v1/stats and proxy endpoints fail over cleanly to gpu2.
	respStats, err := http.Get(tcDead.server.URL + "/v1/stats")
	if err != nil {
		t.Fatalf("GET /v1/stats: %v", err)
	}
	var statsObj struct {
		Workers map[string]map[string]any `json:"workers"`
		Router  RouterTelemetry           `json:"router"`
	}
	if err := json.NewDecoder(respStats.Body).Decode(&statsObj); err != nil {
		t.Fatalf("decode /v1/stats: %v", err)
	}
	respStats.Body.Close()
	if len(statsObj.Workers) != 1 || statsObj.Router.Routes[RouteFailover] != 1 {
		t.Fatalf("unexpected /v1/stats: workers=%d routes=%+v", len(statsObj.Workers), statsObj.Router.Routes)
	}

	for _, ep := range []string{"/v1/models", "/v1/models/test-model-qwen", "/v1/logs", "/", "/index.html"} {
		r, err := http.Get(tcDead.server.URL + ep)
		if err != nil {
			t.Fatalf("GET %s: %v", ep, err)
		}
		_, _ = io.ReadAll(r.Body)
		r.Body.Close()
		if r.StatusCode != http.StatusOK {
			t.Fatalf("GET %s status=%d want 200", ep, r.StatusCode)
		}
	}

	// --- Subtest C (P2-2): Worker recovery unhealthy -> healthy demotes vramHot to ssdParked ---
	bigSession := []map[string]any{
		{"role": "system", "content": "sys"},
		{"role": "user", "content": "recover-test " + strings.Repeat("recovery-payload ", 400)},
	}
	_, hRec1, _ := postChat(t, tcDead.server.URL, buildChatBody(t, bigSession, nil, nil), nil)
	if hRec1.Get("X-Seppia-Worker") != "gpu2" {
		t.Fatalf("expected gpu2, got %s", hRec1.Get("X-Seppia-Worker"))
	}
	tcDead.router.MarkUnhealthy(tcDead.router.workers[2], "simulated restart")
	probeCtx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	tcDead.router.ProbeAll(probeCtx)
	cancel()

	hs := tcDead.router.HealthSnapshot()
	if !hs.Workers[2].Healthy || hs.Workers[2].VRAMHotPrefixes != 0 || hs.Workers[2].SSDParkedPrefixes == 0 {
		t.Fatalf("expected recovered gpu2 to demote vramHot->ssdParked, got %+v", hs.Workers[2])
	}

	// Kill gpu2 -> /health returns 503.
	tcDead.backends[2].Close()
	probeCtx2, cancel2 := context.WithTimeout(context.Background(), 2*time.Second)
	tcDead.router.ProbeAll(probeCtx2)
	cancel2()
	resp503, err := http.Get(tcDead.server.URL + "/health")
	if err != nil {
		t.Fatalf("GET /health (all down): %v", err)
	}
	resp503.Body.Close()
	if resp503.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 when all workers unhealthy, got %d", resp503.StatusCode)
	}
}

func TestInvariant8_AtomicStateFilePersistenceAcrossRestart(t *testing.T) {
	stateDir := t.TempDir()
	stateFile := filepath.Join(stateDir, "affinity.json")

	b0 := newMockBackend("gpu0")
	b1 := newMockBackend("gpu1")
	b2 := newMockBackend("gpu2")
	defer b0.Close()
	defer b1.Close()
	defer b2.Close()

	baseCfg := func() Config {
		cfg := DefaultConfig()
		cfg.StateFile = stateFile
		cfg.Backends = []BackendConfig{
			{Name: "gpu0", URL: b0.server.URL},
			{Name: "gpu1", URL: b1.server.URL},
			{Name: "gpu2", URL: b2.server.URL},
		}
		return cfg
	}

	sysMsgs, tools := sharedSystemTools()
	makeSess := func(tag string) []map[string]any {
		return append(append([]map[string]any{}, sysMsgs...),
			map[string]any{"role": "user", "content": tag + " " + strings.Repeat("persist-body ", 400)},
		)
	}
	s1 := makeSess("persist-s1")
	s2 := makeSess("persist-s2")
	s3 := makeSess("persist-s3")
	s4 := makeSess("persist-s4")

	r1, err := NewRouter(baseCfg(), nil)
	if err != nil {
		t.Fatalf("NewRouter #1: %v", err)
	}
	p1 := NewProxy(r1, baseCfg(), nil)
	srv1 := httptest.NewServer(p1)

	_, h1, _ := postChat(t, srv1.URL, buildChatBody(t, s1, tools, nil), nil)
	_, _, _ = postChat(t, srv1.URL, buildChatBody(t, s2, tools, nil), nil)
	_, _, _ = postChat(t, srv1.URL, buildChatBody(t, s3, tools, nil), nil)
	// Session 4 evicts Session 1 from gpu0 VRAM into gpu0 ssdParked, while s2/s3/s4 remain live in VRAM.
	_, h4, _ := postChat(t, srv1.URL, buildChatBody(t, s4, tools, nil), nil)
	if h1.Get("X-Seppia-Worker") != "gpu0" || h4.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected s1 and s4 on gpu0, got s1=%s s4=%s", h1.Get("X-Seppia-Worker"), h4.Get("X-Seppia-Worker"))
	}

	srv1.Close()
	p1.CloseIdleConnections()
	if err := r1.Close(); err != nil {
		t.Fatalf("Router #1 Close: %v", err)
	}

	entries, err := os.ReadDir(stateDir)
	if err != nil {
		t.Fatalf("ReadDir: %v", err)
	}
	if len(entries) != 1 || entries[0].Name() != "affinity.json" {
		t.Fatalf("expected only affinity.json in state dir, got %v", entries)
	}

	r2, err := NewRouter(baseCfg(), nil)
	if err != nil {
		t.Fatalf("NewRouter #2: %v", err)
	}
	defer r2.Close()
	p2 := NewProxy(r2, baseCfg(), nil)
	defer p2.CloseIdleConnections()
	srv2 := httptest.NewServer(p2)
	defer srv2.Close()

	// Session 1 (was ssdParked) returns -> routes directly to gpu0 via ssd_parked!
	s1Turn2 := append(append([]map[string]any{}, s1...), map[string]any{"role": "assistant", "content": "ok"}, map[string]any{"role": "user", "content": "after restart"})
	code, h1After, _ := postChat(t, srv2.URL, buildChatBody(t, s1Turn2, tools, nil), nil)
	if code != http.StatusOK || h1After.Get("X-Seppia-Worker") != "gpu0" || h1After.Get("X-Seppia-Route") != string(RouteSSDParked) {
		t.Fatalf("after restart s1 expected gpu0/ssd_parked, got code=%d %s/%s", code, h1After.Get("X-Seppia-Worker"), h1After.Get("X-Seppia-Route"))
	}

	// P2-1: Session 2 (was active vramHot on gpu1) ALSO preserved across restart via affinity.json!
	s2Turn2 := append(append([]map[string]any{}, s2...), map[string]any{"role": "assistant", "content": "ok"}, map[string]any{"role": "user", "content": "s2 after restart"})
	code2, h2After, _ := postChat(t, srv2.URL, buildChatBody(t, s2Turn2, tools, nil), nil)
	if code2 != http.StatusOK || h2After.Get("X-Seppia-Worker") != "gpu1" || h2After.Get("X-Seppia-Route") != string(RouteSSDParked) {
		t.Fatalf("after restart s2 expected gpu1/ssd_parked, got code=%d %s/%s", code2, h2After.Get("X-Seppia-Worker"), h2After.Get("X-Seppia-Route"))
	}
}

func TestInvariant9_SSDRestoreSemaphoreBoundsConcurrencyAndCancelUnblocks(t *testing.T) {
	tc := newTestCluster(t, func(cfg *Config) {
		cfg.MaxConcurrentSSDRestores = 2
	})

	makeHuge := func(tag string) []map[string]any {
		return []map[string]any{
			{"role": "system", "content": "huge session system"},
			{"role": "user", "content": tag + " " + strings.Repeat("abcdefghij", 27000)}, // ~67.5K est tokens
		}
	}
	huge := [][]map[string]any{makeHuge("H0"), makeHuge("H1"), makeHuge("H2")}

	for i := 0; i < 3; i++ {
		code, hdr, _ := postChat(t, tc.server.URL, buildChatBody(t, huge[i], nil, nil), nil)
		if code != http.StatusOK || hdr.Get("X-Seppia-Worker") != fmt.Sprintf("gpu%d", i) {
			t.Fatalf("huge %d placement failed: code=%d worker=%s", i, code, hdr.Get("X-Seppia-Worker"))
		}
	}

	for i := 0; i < 3; i++ {
		small := []map[string]any{{"role": "user", "content": fmt.Sprintf("evictor-%d", i)}}
		code, hdr, _ := postChat(t, tc.server.URL, buildChatBody(t, small, nil, nil), nil)
		if code != http.StatusOK || hdr.Get("X-Seppia-Worker") != fmt.Sprintf("gpu%d", i) {
			t.Fatalf("evictor %d expected gpu%d, got code=%d worker=%s", i, i, code, hdr.Get("X-Seppia-Worker"))
		}
	}

	var activePrefills atomic.Int32
	var maxObservedPrefills atomic.Int32
	prefillEntered := make([]chan struct{}, 3)
	prefillRelease := make([]chan struct{}, 3)
	decodeRelease := make([]chan struct{}, 3)

	for i := 0; i < 3; i++ {
		idx := i
		prefillEntered[idx] = make(chan struct{}, 2)
		prefillRelease[idx] = make(chan struct{})
		decodeRelease[idx] = make(chan struct{})

		tc.backends[idx].SetChatHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
			cur := activePrefills.Add(1)
			for {
				prev := maxObservedPrefills.Load()
				if cur <= prev || maxObservedPrefills.CompareAndSwap(prev, cur) {
					break
				}
			}
			prefillEntered[idx] <- struct{}{}

			// Simulate real seppia serve: immediate 200 OK + empty role frame + keep-alive BEFORE prefill finishes!
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fl := w.(http.Flusher)
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n")
			fl.Flush()
			_, _ = io.WriteString(w, ": keep-alive\n\n")
			fl.Flush()

			select {
			case <-prefillRelease[idx]:
			case <-r.Context().Done():
				activePrefills.Add(-1)
				return
			}
			activePrefills.Add(-1)

			// First real decode token -> NOW router must release ssdRestoreSem!
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n")
			fl.Flush()

			select {
			case <-decodeRelease[idx]:
			case <-r.Context().Done():
				return
			}
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			fl.Flush()
		})
	}

	makeReturnBody := func(i int, suffix string) []byte {
		msgs := append(append([]map[string]any{}, huge[i]...),
			map[string]any{"role": "assistant", "content": "prior"},
			map[string]any{"role": "user", "content": suffix},
		)
		return buildChatBody(t, msgs, nil, map[string]any{"stream": true})
	}

	done0 := make(chan http.Header, 1)
	done1 := make(chan http.Header, 1)
	go func() {
		_, hdr, _ := postChat(t, tc.server.URL, makeReturnBody(0, "r0"), nil)
		done0 <- hdr
	}()
	go func() {
		_, hdr, _ := postChat(t, tc.server.URL, makeReturnBody(1, "r1"), nil)
		done1 <- hdr
	}()

	<-prefillEntered[0]
	<-prefillEntered[1]

	// Launch H2 (gpu2) with cancellable context -> MUST block on ssdRestoreSem WITHOUT holding gpu2.inFlight!
	ctxC, cancelC := context.WithCancel(context.Background())
	errC := make(chan error, 1)
	go func() {
		req, _ := http.NewRequestWithContext(ctxC, http.MethodPost, tc.server.URL+"/v1/chat/completions", bytes.NewReader(makeReturnBody(2, "r2-cancel")))
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if resp != nil {
			resp.Body.Close()
		}
		errC <- err
	}()

	// Confirm gpu2 did NOT start prefill even though gpu0/gpu1 already sent 200 + empty role + keep-alive (P0-1)!
	select {
	case <-prefillEntered[2]:
		t.Fatalf("gpu2 started SSD restore prematurely (empty role / keep-alive released semaphore!)")
	case <-time.After(150 * time.Millisecond):
	}
	// P1-4: Verify gpu2.in_flight is 0 while Request C is waiting on ssdRestoreSem!
	if got := tc.router.TelemetrySnapshot().Workers["gpu2"].InFlight; got != 0 {
		t.Fatalf("expected gpu2 in_flight=0 while waiting on ssdRestoreSem, got %d", got)
	}

	// Cancel Request C -> must unblock immediately without waiting for gpu0/gpu1!
	cancelStart := time.Now()
	cancelC()
	select {
	case err := <-errC:
		if err == nil {
			t.Fatalf("expected cancelled request error, got nil")
		}
		if time.Since(cancelStart) > time.Second {
			t.Fatalf("cancelled request took too long to unblock: %v", time.Since(cancelStart))
		}
	case <-time.After(2 * time.Second):
		t.Fatalf("cancelled request stalled waiting on ssdRestoreSem")
	}

	// Wait for router to finish recording Request C cancel cleanly.
	waitUntil(t, time.Second, "client_cancels >= 1", func() bool {
		return tc.router.TelemetrySnapshot().ClientCancels >= 1
	})

	// Launch Request D for H2 (gpu2) -> still blocked until one prefill finishes.
	done2 := make(chan http.Header, 1)
	go func() {
		_, hdr, _ := postChat(t, tc.server.URL, makeReturnBody(2, "r2-run"), nil)
		done2 <- hdr
	}()
	select {
	case <-prefillEntered[2]:
		t.Fatalf("gpu2 entered prefill before either gpu0 or gpu1 produced first real token!")
	case <-time.After(120 * time.Millisecond):
	}

	// Release gpu0's PREFILL only (keep gpu0 decoding open!) -> first real token releases sem, unblocking gpu2!
	close(prefillRelease[0])
	select {
	case <-prefillEntered[2]:
	case <-time.After(2 * time.Second):
		t.Fatalf("gpu2 did not unblock after gpu0 produced first real decode token")
	}

	close(prefillRelease[1])
	close(prefillRelease[2])
	close(decodeRelease[0])
	close(decodeRelease[1])
	close(decodeRelease[2])

	h0 := <-done0
	h1 := <-done1
	h2 := <-done2
	if h0.Get("X-Seppia-Worker") != "gpu0" || h0.Get("X-Seppia-Route") != string(RouteSSDParked) {
		t.Fatalf("H0 expected gpu0/ssd_parked, got %s/%s", h0.Get("X-Seppia-Worker"), h0.Get("X-Seppia-Route"))
	}
	if h1.Get("X-Seppia-Worker") != "gpu1" || h1.Get("X-Seppia-Route") != string(RouteSSDParked) {
		t.Fatalf("H1 expected gpu1/ssd_parked, got %s/%s", h1.Get("X-Seppia-Worker"), h1.Get("X-Seppia-Route"))
	}
	if h2.Get("X-Seppia-Worker") != "gpu2" || h2.Get("X-Seppia-Route") != string(RouteSSDParked) {
		t.Fatalf("H2 expected gpu2/ssd_parked, got %s/%s", h2.Get("X-Seppia-Worker"), h2.Get("X-Seppia-Route"))
	}

	if maxObservedPrefills.Load() != 2 {
		t.Fatalf("expected maxObservedPrefills=2, got %d", maxObservedPrefills.Load())
	}
	waitUntil(t, 2*time.Second, "all workers idle and ssd_restores_active == 0", func() bool {
		tel := tc.router.TelemetrySnapshot()
		return tel.SSDRestoresActive == 0 &&
			tel.SSDRestoresTotal >= 3 &&
			tel.Workers["gpu0"].InFlight == 0 &&
			tel.Workers["gpu1"].InFlight == 0 &&
			tel.Workers["gpu2"].InFlight == 0
	})
}

func TestRealSeppiaSSELifecycle_NoCorruptVRAMOnCancelOrErrorAndDoneImmediateRelease(t *testing.T) {
	tc := newTestCluster(t, nil)

	// Place a real >=1024-token session S1 into gpu0's vramHot.
	s1 := []map[string]any{
		{"role": "system", "content": "sys"},
		{"role": "user", "content": "anchor-s1 " + strings.Repeat("anchor-text ", 400)},
	}
	s2 := []map[string]any{{"role": "user", "content": "anchor-s2"}}
	s3 := []map[string]any{{"role": "user", "content": "anchor-s3"}}
	_, h1, _ := postChat(t, tc.server.URL, buildChatBody(t, s1, nil, nil), nil)
	_, _, _ = postChat(t, tc.server.URL, buildChatBody(t, s2, nil, nil), nil)
	_, _, _ = postChat(t, tc.server.URL, buildChatBody(t, s3, nil, nil), nil)
	if h1.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected s1 on gpu0, got %s", h1.Get("X-Seppia-Worker"))
	}
	origRoot := tc.router.workers[0].vramHotRoot

	// --- Subtest A (P0-3): Early cancel after seppia's immediate 200 + empty role frame + keep-alive
	// must NOT overwrite gpu0's vramHot or demote s1 into ssdParked! ---
	intruder := []map[string]any{
		{"role": "system", "content": "sys"},
		{"role": "user", "content": "cancelled-intruder " + strings.Repeat("intruder ", 400)},
	}
	tc.backends[0].SetChatHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl := w.(http.Flusher)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n")
		fl.Flush()
		_, _ = io.WriteString(w, ": keep-alive\n\n")
		fl.Flush()
		<-r.Context().Done()
	})

	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, tc.server.URL+"/v1/chat/completions", bytes.NewReader(buildChatBody(t, intruder, nil, map[string]any{"stream": true})))
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("intruder Do: %v", err)
	}
	br := bufio.NewReader(resp.Body)
	if _, err := br.ReadString('\n'); err != nil {
		t.Fatalf("read role chunk: %v", err)
	}
	cancel()
	resp.Body.Close()

	waitUntil(t, time.Second, "gpu0 released after cancel", func() bool {
		return tc.router.TelemetrySnapshot().Workers["gpu0"].InFlight == 0
	})

	tc.router.mu.Lock()
	gotRootAfterCancel := tc.router.workers[0].vramHotRoot
	gotSSDAfterCancel := tc.router.workers[0].ssdParked.Len()
	tc.router.mu.Unlock()
	if gotRootAfterCancel != origRoot || gotSSDAfterCancel != 0 {
		t.Fatalf("early SSE cancel corrupted vramHot/ssdParked! root=%s want=%s ssd=%d", gotRootAfterCancel, origRoot, gotSSDAfterCancel)
	}

	// --- Subtest B (P0-3): SSE "error" after empty role frame (e.g. 504 timeout in queue) must NOT corrupt vramHot! ---
	tc.backends[0].SetChatHandler(func(w http.ResponseWriter, _ *http.Request, _ []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl := w.(http.Flusher)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n")
		fl.Flush()
		_, _ = io.WriteString(w, "data: {\"error\":{\"message\":\"request timed out\",\"type\":\"timeout_error\",\"code\":504}}\n\n")
		fl.Flush()
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		fl.Flush()
	})
	// Make gpu0 the oldest idle GPU again by touching gpu1 and gpu2 first.
	tc.backends[1].SetChatHandler(nil)
	tc.backends[2].SetChatHandler(nil)
	_, _, _ = postChat(t, tc.server.URL, buildChatBody(t, s2, nil, nil), nil)
	_, _, _ = postChat(t, tc.server.URL, buildChatBody(t, s3, nil, nil), nil)

	erroredIntruder := []map[string]any{
		{"role": "system", "content": "sys"},
		{"role": "user", "content": "errored-intruder " + strings.Repeat("err ", 400)},
	}
	codeErr, hErr, _ := postChat(t, tc.server.URL, buildChatBody(t, erroredIntruder, nil, map[string]any{"stream": true}), nil)
	if codeErr != http.StatusOK || hErr.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected errored intruder on gpu0, got code=%d worker=%s", codeErr, hErr.Get("X-Seppia-Worker"))
	}
	tc.router.mu.Lock()
	gotRootAfterErr := tc.router.workers[0].vramHotRoot
	gotSSDAfterErr := tc.router.workers[0].ssdParked.Len()
	tc.router.mu.Unlock()
	if gotRootAfterErr != origRoot || gotSSDAfterErr != 0 {
		t.Fatalf("SSE error frame corrupted vramHot/ssdParked! root=%s want=%s ssd=%d", gotRootAfterErr, origRoot, gotSSDAfterErr)
	}

	// --- Subtest C (P2-3): [DONE] immediately commits & releases worker even while upstream TCP stays open! ---
	holdEOF := make(chan struct{})
	tc.backends[0].SetChatHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl := w.(http.Flusher)
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n")
		fl.Flush()
		// Real decode via reasoning_content!
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking...\"}}]}\n\n")
		fl.Flush()
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		fl.Flush()
		select {
		case <-holdEOF:
		case <-r.Context().Done():
		}
	})

	s1Turn2 := append(append([]map[string]any{}, s1...), map[string]any{"role": "assistant", "content": "ok"}, map[string]any{"role": "user", "content": "done-fast-release"})
	reqDone, _ := http.NewRequest(http.MethodPost, tc.server.URL+"/v1/chat/completions", bytes.NewReader(buildChatBody(t, s1Turn2, nil, map[string]any{"stream": true})))
	reqDone.Header.Set("Content-Type", "application/json")
	respDone, err := http.DefaultClient.Do(reqDone)
	if err != nil {
		t.Fatalf("done-fast-release Do: %v", err)
	}
	sc := bufio.NewScanner(respDone.Body)
	for sc.Scan() {
		if strings.Contains(sc.Text(), "[DONE]") {
			break
		}
	}

	// While upstream is STILL holding TCP open (holdEOF not closed!), gpu0.in_flight MUST already be 0!
	waitUntil(t, time.Second, "gpu0 released immediately after [DONE]", func() bool {
		return tc.router.TelemetrySnapshot().Workers["gpu0"].InFlight == 0
	})
	close(holdEOF)
	_, _ = io.Copy(io.Discard, respDone.Body)
	respDone.Body.Close()
}

func TestActiveHealthPoller_NoStaleRunningSpillAndNoLoadDoubleCount(t *testing.T) {
	tc := newTestCluster(t, func(cfg *Config) {
		cfg.ShortSpillTokens = 8192
		cfg.LongAffinityTokens = 16384
		cfg.MaxAffinityQueue = 2
	})

	// Part A: Verify loadLocked() does NOT double-count inFlight + remoteWaiting!
	w0 := tc.router.workers[0]
	tc.router.mu.Lock()
	w0.inFlight = 1
	w0.remoteRunning = true
	w0.remoteWaiting = 0
	if got := w0.loadLocked(); got != 1 {
		tc.router.mu.Unlock()
		t.Fatalf("expected load=1 (not double-counted), got %d", got)
	}
	w0.inFlight = 2
	w0.remoteRunning = true
	w0.remoteWaiting = 1
	if got := w0.loadLocked(); got != 2 {
		tc.router.mu.Unlock()
		t.Fatalf("expected load=2 (1 running + 1 waiting, not 3), got %d", got)
	}
	w0.inFlight = 0
	w0.remoteRunning = true
	w0.remoteWaiting = 1
	if got := w0.loadLocked(); got != 2 {
		tc.router.mu.Unlock()
		t.Fatalf("expected external load=2 (1 running + 1 waiting), got %d", got)
	}
	w0.inFlight = 0
	w0.remoteRunning = false
	w0.remoteWaiting = 0
	tc.router.mu.Unlock()

	// Part B (P0-2): Slow /health probe captured running=true WHILE Turn 1 was in-flight,
	// then returned AFTER Turn 1 released to idle -> must NOT mark gpu0 busy or spill Turn 2!
	healthEntered := make(chan struct{}, 2)
	healthRelease := make(chan struct{})
	tc.backends[0].SetHealthHandler(func(w http.ResponseWriter, r *http.Request) {
		select {
		case healthEntered <- struct{}{}:
		default:
		}
		select {
		case <-healthRelease:
		case <-r.Context().Done():
			return
		}
		// Return stale running=true from when Turn 1 was still running!
		writeJSON(w, http.StatusOK, map[string]any{
			"status": "ok", "model": "test-model-qwen", "running": true, "waiting": 0, "max_queue": 4,
		})
	})

	turn1Entered := make(chan struct{}, 1)
	turn1Release := make(chan struct{})
	tc.backends[0].SetChatHandler(func(w http.ResponseWriter, _ *http.Request, _ []byte) {
		turn1Entered <- struct{}{}
		<-turn1Release
		writeJSON(w, http.StatusOK, map[string]any{"id": "t1", "choices": []any{}})
	})

	shortSession := []map[string]any{
		{"role": "system", "content": "sys"},
		{"role": "user", "content": "fast turn-2 test"},
	}

	doneT1 := make(chan http.Header, 1)
	go func() {
		_, hdr, _ := postChat(t, tc.server.URL, buildChatBody(t, shortSession, nil, nil), nil)
		doneT1 <- hdr
	}()
	<-turn1Entered

	// Kick off /health probe while Turn 1 is actively running!
	probeDone := make(chan struct{})
	go func() {
		tc.router.probeWorker(context.Background(), tc.router.workers[0])
		close(probeDone)
	}()
	<-healthEntered

	// Finish Turn 1 BEFORE the stale /health probe returns!
	close(turn1Release)
	hT1 := <-doneT1
	if hT1.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected turn 1 on gpu0, got %s", hT1.Get("X-Seppia-Worker"))
	}

	// Now let the stale /health probe (with running=true) return!
	close(healthRelease)
	<-probeDone
	tc.backends[0].SetChatHandler(nil)

	// Immediate Turn 2 (<10ms later) MUST hit gpu0/vram_hot, NOT spill_short!
	t2Msgs := append(append([]map[string]any{}, shortSession...),
		map[string]any{"role": "assistant", "content": "ok"},
		map[string]any{"role": "user", "content": "turn 2"},
	)
	_, hT2, _ := postChat(t, tc.server.URL, buildChatBody(t, t2Msgs, nil, nil), nil)
	if hT2.Get("X-Seppia-Worker") != "gpu0" || hT2.Get("X-Seppia-Route") != string(RouteVRAMHot) {
		t.Fatalf("stale /health probe caused false spill! got %s/%s want gpu0/vram_hot", hT2.Get("X-Seppia-Worker"), hT2.Get("X-Seppia-Route"))
	}
}

func TestSplitTCPReadSSEUsageAnd600MessageDemotionPreservesSessions(t *testing.T) {
	// --- Subtest A: Split TCP writes inside a single SSE usage line ---
	tc := newTestCluster(t, func(cfg *Config) {
		cfg.MaxPrefixesPerWorker = 64
	})

	tc.backends[0].SetChatHandler(func(w http.ResponseWriter, _ *http.Request, _ []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl := w.(http.Flusher)
		parts := []string{
			"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
			"data: {\"id\":\"u1\",",
			"\"choices\":[],\"usage\":{",
			"\"prompt_tokens\":9876,\"completion_tokens\":42,",
			"\"prompt_tokens_details\":{\"cached_tokens\":8765}}}\n\n",
			"data: [DONE]\n\n",
		}
		for _, p := range parts {
			_, _ = io.WriteString(w, p)
			fl.Flush()
			time.Sleep(5 * time.Millisecond)
		}
	})

	_, _, _ = postChat(t, tc.server.URL, buildChatBody(t, []map[string]any{{"role": "user", "content": "split-sse"}}, nil, map[string]any{"stream": true}), nil)
	waitUntil(t, time.Second, "split SSE usage extracted", func() bool {
		tel := tc.router.TelemetrySnapshot()
		return tel.PromptTokensTotal == 9876 && tel.CachedTokensTotal == 8765 && tel.CompletionTokens == 42
	})
	tc.backends[0].SetChatHandler(nil)

	// --- Subtest B (P1-5): 600-message session demotion compacts to <=17 checkpoints and preserves other sessions! ---
	// Park 3 normal >=1024-token sessions on gpu0 first.
	tc2 := newTestCluster(t, func(cfg *Config) {
		cfg.MaxPrefixesPerWorker = 64
	})
	makeSess := func(tag string) []map[string]any {
		return []map[string]any{
			{"role": "system", "content": "shared"},
			{"role": "user", "content": tag + " " + strings.Repeat("body-text ", 500)},
		}
	}
	p1 := makeSess("parked-one")
	p2 := makeSess("parked-two")
	p3 := makeSess("parked-three")

	// Fill gpu1 and gpu2 so gpu0 stays the target for our demotion sequence.
	_, _, _ = postChat(t, tc2.server.URL, buildChatBody(t, p1, nil, nil), nil)
	_, _, _ = postChat(t, tc2.server.URL, buildChatBody(t, makeSess("pin-gpu1"), nil, nil), nil)
	_, _, _ = postChat(t, tc2.server.URL, buildChatBody(t, makeSess("pin-gpu2"), nil, nil), nil)

	touchOther := func() {
		_, _, _ = postChat(t, tc2.server.URL, buildChatBody(t, makeSess("pin-gpu1"), nil, nil), nil)
		_, _, _ = postChat(t, tc2.server.URL, buildChatBody(t, makeSess("pin-gpu2"), nil, nil), nil)
	}

	// Displace p1 -> p2 -> p3 on gpu0 (so p1, p2 are in gpu0.ssdParked, p3 in gpu0.vramHot).
	_, hP2, _ := postChat(t, tc2.server.URL, buildChatBody(t, p2, nil, nil), nil)
	touchOther()
	_, hP3, _ := postChat(t, tc2.server.URL, buildChatBody(t, p3, nil, nil), nil)
	touchOther()
	if hP2.Get("X-Seppia-Worker") != "gpu0" || hP3.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected p2/p3 on gpu0, got %s/%s", hP2.Get("X-Seppia-Worker"), hP3.Get("X-Seppia-Worker"))
	}

	// Now run a giant 600-message session on gpu0 (displacing p3 to ssdParked).
	huge600 := []map[string]any{{"role": "system", "content": "agent system"}}
	for i := 0; i < 600; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		huge600 = append(huge600, map[string]any{"role": role, "content": fmt.Sprintf("turn-%04d %s", i, strings.Repeat("x", 40))})
	}
	_, h600, _ := postChat(t, tc2.server.URL, buildChatBody(t, huge600, nil, nil), nil)
	touchOther()
	if h600.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected 600-msg session on gpu0, got %s", h600.Get("X-Seppia-Worker"))
	}

	// Displace the 600-message session with a new session on gpu0.
	_, hAfter600, _ := postChat(t, tc2.server.URL, buildChatBody(t, makeSess("after-600"), nil, nil), nil)
	touchOther()
	if hAfter600.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected after-600 on gpu0, got %s", hAfter600.Get("X-Seppia-Worker"))
	}

	// Check gpu0.ssdParked count: p1(1) + p2(1) + p3(1) + huge600(<=17) <= 20 << 64!
	ssdCount := tc2.router.HealthSnapshot().Workers[0].SSDParkedPrefixes
	if ssdCount > 25 {
		t.Fatalf("600-message session was not compacted on demotion! ssd_parked=%d (expected <=20)", ssdCount)
	}

	// Verify p1 (the oldest session!) AND huge600 BOTH still hit gpu0 via ssd_parked!
	p1Turn2 := append(append([]map[string]any{}, p1...), map[string]any{"role": "assistant", "content": "ok"}, map[string]any{"role": "user", "content": "still here"})
	_, hP1Back, _ := postChat(t, tc2.server.URL, buildChatBody(t, p1Turn2, nil, nil), nil)
	if hP1Back.Get("X-Seppia-Worker") != "gpu0" || hP1Back.Get("X-Seppia-Route") != string(RouteSSDParked) {
		t.Fatalf("600-msg session evicted p1! got %s/%s want gpu0/ssd_parked", hP1Back.Get("X-Seppia-Worker"), hP1Back.Get("X-Seppia-Route"))
	}

	huge600TurnNext := append(append([]map[string]any{}, huge600...), map[string]any{"role": "user", "content": "turn-601"})
	_, h600Back, _ := postChat(t, tc2.server.URL, buildChatBody(t, huge600TurnNext, nil, nil), nil)
	if h600Back.Get("X-Seppia-Worker") != "gpu0" || h600Back.Get("X-Seppia-Route") != string(RouteSSDParked) {
		t.Fatalf("huge 600-msg session lost its own ssd_parked affinity! got %s/%s", h600Back.Get("X-Seppia-Worker"), h600Back.Get("X-Seppia-Route"))
	}
}

func TestRequestTimeoutZeroUnlimitedAndErrorCleanup(t *testing.T) {
	cfg := DefaultConfig()
	if cfg.RequestTimeout != 0 {
		t.Fatalf("expected DefaultConfig().RequestTimeout == 0, got %v", cfg.RequestTimeout)
	}

	tc := newTestCluster(t, nil)
	if tc.router.cfg.RequestTimeout != 0 {
		t.Fatalf("NewRouter rewrote RequestTimeout=0 to %v", tc.router.cfg.RequestTimeout)
	}
	if tr, ok := tc.proxy.client.Transport.(*http.Transport); !ok || tr.ResponseHeaderTimeout != 0 {
		t.Fatalf("expected ResponseHeaderTimeout == 0 when RequestTimeout == 0")
	}

	// Verify 400 and 500 backend errors do NOT leak in_flight or pollute vramHot/ssdParked.
	for _, status := range []int{http.StatusBadRequest, http.StatusInternalServerError} {
		st := status
		for _, b := range tc.backends {
			b.SetChatHandler(func(w http.ResponseWriter, _ *http.Request, _ []byte) {
				writeOpenAIError(w, st, "simulated backend error")
			})
		}
		code, _, _ := postChat(t, tc.server.URL, buildChatBody(t, []map[string]any{
			{"role": "user", "content": fmt.Sprintf("err-%d %s", st, strings.Repeat("e", 5000))},
		}, nil, nil), nil)
		if code != st {
			t.Fatalf("expected status %d, got %d", st, code)
		}
		for _, h := range tc.router.HealthSnapshot().Workers {
			if h.InFlight != 0 || h.VRAMHotPrefixes != 0 || h.SSDParkedPrefixes != 0 {
				t.Fatalf("status %d leaked state on %s: %+v", st, h.Name, h)
			}
		}
	}
}

func TestParseBackends(t *testing.T) {
	got, err := parseBackends(" gpu0=http://127.0.0.1:18090/ , gpu1=http://127.0.0.1:18091 ")
	if err != nil {
		t.Fatalf("parseBackends valid: %v", err)
	}
	if len(got) != 2 || got[0].Name != "gpu0" || got[0].URL != "http://127.0.0.1:18090" || got[1].Name != "gpu1" {
		t.Fatalf("unexpected parsed backends: %+v", got)
	}
	for _, bad := range []string{"", "gpu0", "gpu0=ftp://127.0.0.1:80", "gpu0=http://a,gpu0=http://b", "=http://a"} {
		if _, err := parseBackends(bad); err == nil {
			t.Fatalf("expected error for invalid backends %q", bad)
		}
	}
}

func TestParkedLRUEvictionAndSmallSessionNotParked(t *testing.T) {
	lru := NewParkedLRU(3)
	now := time.Now()
	lru.Put("h1", 1000, now)
	lru.Put("h2", 2000, now.Add(time.Second))
	lru.Put("h3", 3000, now.Add(2*time.Second))
	lru.Put("h1", 1000, now.Add(3*time.Second))
	lru.Put("h4", 4000, now.Add(4*time.Second))
	if lru.Len() != 3 {
		t.Fatalf("expected len=3, got %d", lru.Len())
	}
	if _, ok := lru.Peek("h2"); ok {
		t.Fatalf("expected h2 to be evicted from LRU")
	}
	if _, ok := lru.Peek("h1"); !ok {
		t.Fatalf("expected refreshed h1 to remain in LRU")
	}

	tc := newTestCluster(t, nil)
	tiny := []map[string]any{{"role": "user", "content": "tiny session one"}}
	s2 := []map[string]any{{"role": "user", "content": "tiny session two"}}
	s3 := []map[string]any{{"role": "user", "content": "tiny session three"}}
	s4 := []map[string]any{{"role": "user", "content": "displacer session four"}}
	_, _, _ = postChat(t, tc.server.URL, buildChatBody(t, tiny, nil, nil), nil)
	_, _, _ = postChat(t, tc.server.URL, buildChatBody(t, s2, nil, nil), nil)
	_, _, _ = postChat(t, tc.server.URL, buildChatBody(t, s3, nil, nil), nil)
	_, _, _ = postChat(t, tc.server.URL, buildChatBody(t, s4, nil, nil), nil)

	health := tc.router.HealthSnapshot()
	if health.Workers[0].SSDParkedPrefixes != 0 {
		t.Fatalf("tiny <1024-token session should not be parked, got ssd_parked=%d", health.Workers[0].SSDParkedPrefixes)
	}
}

func TestPriority4_AllWorkersBusyLeastLoaded(t *testing.T) {
	tc := newTestCluster(t, nil)

	entered := make([]chan struct{}, 3)
	release := make([]chan struct{}, 3)
	for i := 0; i < 3; i++ {
		idx := i
		entered[idx] = make(chan struct{}, 4)
		release[idx] = make(chan struct{})
		tc.backends[idx].SetChatHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
			entered[idx] <- struct{}{}
			select {
			case <-release[idx]:
			case <-r.Context().Done():
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{"id": "busy", "choices": []any{}})
		})
	}

	var wg sync.WaitGroup
	for i := 0; i < 3; i++ {
		idx := i
		wg.Add(1)
		go func() {
			defer wg.Done()
			body := buildChatBody(t, []map[string]any{{"role": "user", "content": fmt.Sprintf("occupy-%d", idx)}}, nil, nil)
			postChat(t, tc.server.URL, body, nil)
		}()
		<-entered[idx]
	}

	h4Ch := make(chan http.Header, 1)
	wg.Add(1)
	go func() {
		defer wg.Done()
		body := buildChatBody(t, []map[string]any{{"role": "user", "content": "new-when-all-busy"}}, nil, nil)
		_, hdr, _ := postChat(t, tc.server.URL, body, nil)
		h4Ch <- hdr
	}()
	<-entered[0]

	for i := 0; i < 3; i++ {
		close(release[i])
	}
	wg.Wait()

	h4 := <-h4Ch
	if h4.Get("X-Seppia-Worker") != "gpu0" || h4.Get("X-Seppia-Route") != string(RouteLeastLoaded) {
		t.Fatalf("expected gpu0/least_loaded, got %s/%s", h4.Get("X-Seppia-Worker"), h4.Get("X-Seppia-Route"))
	}
}

func TestSSDParkedBusySpillAndWaitAndLongestMatchPreference(t *testing.T) {
	tc := newTestCluster(t, func(cfg *Config) {
		cfg.ShortSpillTokens = 8192
		cfg.LongAffinityTokens = 16384
		cfg.MaxAffinityQueue = 2
	})

	longMsgs := []map[string]any{
		{"role": "system", "content": "sys"},
		{"role": "user", "content": "long-ssd " + strings.Repeat("token-block-12345678", 4000)}, // ~20K tokens
	}
	s2 := []map[string]any{{"role": "user", "content": "s2"}}
	s3 := []map[string]any{{"role": "user", "content": "s3"}}
	displacer := []map[string]any{{"role": "user", "content": "displacer-on-gpu0"}}

	_, _, _ = postChat(t, tc.server.URL, buildChatBody(t, longMsgs, nil, nil), nil)
	_, _, _ = postChat(t, tc.server.URL, buildChatBody(t, s2, nil, nil), nil)
	_, _, _ = postChat(t, tc.server.URL, buildChatBody(t, s3, nil, nil), nil)
	_, hd, _ := postChat(t, tc.server.URL, buildChatBody(t, displacer, nil, nil), nil)
	if hd.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected displacer on gpu0, got %s", hd.Get("X-Seppia-Worker"))
	}

	gpu0Entered := make(chan struct{}, 4)
	gpu0Release := make(chan struct{})
	tc.backends[0].SetChatHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
		gpu0Entered <- struct{}{}
		select {
		case <-gpu0Release:
		case <-r.Context().Done():
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"id": "ok", "choices": []any{}})
	})

	doneBusy := make(chan http.Header, 1)
	go func() {
		d2 := append(append([]map[string]any{}, displacer...), map[string]any{"role": "assistant", "content": "ok"}, map[string]any{"role": "user", "content": "busy"})
		_, hdr, _ := postChat(t, tc.server.URL, buildChatBody(t, d2, nil, nil), nil)
		doneBusy <- hdr
	}()
	<-gpu0Entered

	// Also verify P1-4: RouteSSDParkedWait must NOT consume ssdRestoreSem!
	doneWait := make(chan http.Header, 1)
	go func() {
		l2 := append(append([]map[string]any{}, longMsgs...), map[string]any{"role": "assistant", "content": "ok"}, map[string]any{"role": "user", "content": "resume"})
		_, hdr, _ := postChat(t, tc.server.URL, buildChatBody(t, l2, nil, nil), nil)
		doneWait <- hdr
	}()
	<-gpu0Entered

	close(gpu0Release)
	<-doneBusy
	hWait := <-doneWait
	if hWait.Get("X-Seppia-Worker") != "gpu0" || hWait.Get("X-Seppia-Route") != string(RouteSSDParkedWait) {
		t.Fatalf("expected gpu0/ssd_parked_wait, got %s/%s", hWait.Get("X-Seppia-Worker"), hWait.Get("X-Seppia-Route"))
	}

	// P2-5: Busy worker with >=LongAffinityTokens (30K) SSD match beats idle worker with tiny 1K SSD match.
	fp := Fingerprint{
		Prefixes: []PrefixEntry{
			{Hash: "short-root", EstTokens: 1200, MsgIdx: 1},
			{Hash: "deep-turn", EstTokens: 30000, MsgIdx: 5},
		},
		TotalEstTokens: 31000,
	}
	now := time.Now()
	tc.router.mu.Lock()
	tc.router.workers[0].vramHot = make(map[string]int)
	tc.router.workers[1].vramHot = make(map[string]int)
	tc.router.workers[2].vramHot = make(map[string]int)
	tc.router.workers[1].ssdParked.Put("short-root", 1200, now) // idle, tiny match
	tc.router.workers[2].ssdParked.Put("deep-turn", 30000, now) // busy (load=1 < 2), deep >=16K match
	tc.router.workers[2].inFlight = 1
	tc.router.mu.Unlock()

	sel, err := tc.router.Select(fp, nil)
	if err != nil {
		t.Fatalf("Select: %v", err)
	}
	tc.router.ReleaseReservation(sel.Worker)
	tc.router.ReleaseReservation(tc.router.workers[2])
	if sel.Worker.Name != "gpu2" || sel.Route != RouteSSDParkedWait {
		t.Fatalf("expected deep 30K match on gpu2/ssd_parked_wait to beat tiny 1.2K idle match, got %s/%s", sel.Worker.Name, sel.Route)
	}
}

func TestConcurrentRaceStress(t *testing.T) {
	stateFile := filepath.Join(t.TempDir(), "stress-affinity.json")
	tc := newTestCluster(t, func(cfg *Config) {
		cfg.StateFile = stateFile
		cfg.HealthInterval = 25 * time.Millisecond
	})
	tc.router.StartHealthLoop()

	sysMsgs, tools := sharedSystemTools()
	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		id := g
		wg.Add(1)
		go func() {
			defer wg.Done()
			msgs := append(append([]map[string]any{}, sysMsgs...),
				map[string]any{"role": "user", "content": fmt.Sprintf("stress-%d %s", id, strings.Repeat("w", 2000))},
			)
			for turn := 0; turn < 4; turn++ {
				if turn > 0 {
					msgs = append(msgs,
						map[string]any{"role": "assistant", "content": fmt.Sprintf("a-%d-%d", id, turn)},
						map[string]any{"role": "user", "content": fmt.Sprintf("u-%d-%d", id, turn)},
					)
				}
				code, _, _ := postChat(t, tc.server.URL, buildChatBody(t, msgs, tools, nil), nil)
				if code != http.StatusOK {
					t.Errorf("stress g=%d turn=%d status=%d", id, turn, code)
				}
				if turn%2 == 0 {
					resp, err := http.Get(tc.server.URL + "/v1/stats")
					if err == nil {
						_, _ = io.ReadAll(resp.Body)
						resp.Body.Close()
					}
					respH, err := http.Get(tc.server.URL + "/health")
					if err == nil {
						_, _ = io.ReadAll(respH.Body)
						respH.Body.Close()
					}
				}
			}
		}()
	}
	wg.Wait()

	tel := tc.router.TelemetrySnapshot()
	if tel.TotalRequests != 64 {
		t.Fatalf("expected 64 total stress requests, got %d", tel.TotalRequests)
	}
	for name, wv := range tel.Workers {
		if wv.InFlight != 0 {
			t.Fatalf("worker %s leaked in_flight=%d", name, wv.InFlight)
		}
	}
}

func postJSON(t *testing.T, url string, body []byte, headers map[string]string) (int, http.Header, []byte) {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		t.Fatalf("NewRequest POST %s: %v", url, err)
	}
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("Do POST %s: %v", url, err)
	}
	defer resp.Body.Close()
	out, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("ReadAll POST %s: %v", url, err)
	}
	return resp.StatusCode, resp.Header, out
}

func doMethod(t *testing.T, method, url string) (int, http.Header, []byte) {
	t.Helper()
	req, err := http.NewRequest(method, url, nil)
	if err != nil {
		t.Fatalf("NewRequest %s %s: %v", method, url, err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("Do %s %s: %v", method, url, err)
	}
	defer resp.Body.Close()
	out, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("ReadAll %s %s: %v", method, url, err)
	}
	return resp.StatusCode, resp.Header, out
}

func mustMarshalJSON(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	return b
}

func TestAnthropicFingerprinting_CCHMaskingZeroCopyAndVRAMHotRouting(t *testing.T) {
	// 1. Claude Code x-anthropic-billing-header cch=...; normalization (string & array system blocks).
	sysStr1 := "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=1a2b3;You are Claude Code."
	sysStr2 := "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=9f8e7;You are Claude Code."
	bodyStr1 := mustMarshalJSON(t, map[string]any{
		"model":      "test-model-qwen",
		"max_tokens": 256,
		"system":     sysStr1,
		"messages":   []any{map[string]any{"role": "user", "content": "fix bug alpha"}},
	})
	bodyStr2 := mustMarshalJSON(t, map[string]any{
		"model":      "test-model-qwen",
		"max_tokens": 256,
		"system":     sysStr2,
		"messages": []any{
			map[string]any{"role": "user", "content": "fix bug alpha"},
			map[string]any{"role": "assistant", "content": "working on alpha"},
			map[string]any{"role": "user", "content": "add tests"},
		},
	})

	fpStr1 := FingerprintAnthropicRequest(bodyStr1, "")
	fpStr2 := FingerprintAnthropicRequest(bodyStr2, "")
	if fpStr1.Empty() || len(fpStr2.Prefixes) != 3 {
		t.Fatalf("unexpected Anthropic prefixes: len1=%d len2=%d", len(fpStr1.Prefixes), len(fpStr2.Prefixes))
	}
	if fpStr1.RootHash() != fpStr2.Prefixes[0].Hash {
		t.Fatalf("changing cch= in string system broke prefix continuity! h1=%s h2=%s", fpStr1.RootHash(), fpStr2.Prefixes[0].Hash)
	}

	// Non-billing text containing cch= must NOT be masked.
	nonBill1 := mustMarshalJSON(t, map[string]any{
		"system":   "regular prompt cch=1a2b3; end",
		"messages": []any{map[string]any{"role": "user", "content": "hi"}},
	})
	nonBill2 := mustMarshalJSON(t, map[string]any{
		"system":   "regular prompt cch=9f8e7; end",
		"messages": []any{map[string]any{"role": "user", "content": "hi"}},
	})
	if FingerprintAnthropicRequest(nonBill1, "").RootHash() == FingerprintAnthropicRequest(nonBill2, "").RootHash() {
		t.Fatalf("non-billing system prompt cch= should not be masked")
	}

	// Array system blocks with rotating cch= + moving cache_control + thinking signature ignored.
	makeClaudeArrayBody := func(cch string, cacheOnFirst bool, sig string, extraMsgs ...any) []byte {
		user1Part := map[string]any{"type": "text", "text": "inspect repo alpha"}
		if cacheOnFirst {
			user1Part["cache_control"] = map[string]any{"type": "ephemeral"}
		}
		msgs := []any{
			map[string]any{"role": "user", "content": []any{user1Part}},
		}
		if sig != "" {
			msgs = append(msgs, map[string]any{
				"role": "assistant",
				"content": []any{
					map[string]any{"type": "thinking", "thinking": "checking files", "signature": sig},
					map[string]any{"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": map[string]any{"b": 2, "a": 1}},
				},
			})
		}
		msgs = append(msgs, extraMsgs...)
		return mustMarshalJSON(t, map[string]any{
			"model":      "test-model-qwen",
			"max_tokens": 512,
			"system": []any{
				map[string]any{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.101; cc_entrypoint=cli; cch=" + cch + ";"},
				map[string]any{"type": "text", "text": "You are Claude Code. " + strings.Repeat("RULE ", 200), "cache_control": map[string]any{"type": "ephemeral"}},
			},
			"tools": []any{map[string]any{
				"name": "read_file", "description": "read a file",
				"input_schema": map[string]any{"type": "object", "properties": map[string]any{"a": map[string]any{"type": "integer"}}},
			}},
			"messages": msgs,
		})
	}
	arrTurn1 := makeClaudeArrayBody("1a2b3", true, "")
	arrTurn2 := makeClaudeArrayBody("9f8e7", false, "sig-v1", map[string]any{
		"role": "user",
		"content": []any{
			map[string]any{"type": "tool_result", "tool_use_id": "toolu_1", "content": "file contents", "cache_control": map[string]any{"type": "ephemeral"}},
		},
	})
	arrTurn2DiffSig := makeClaudeArrayBody("dead0", false, "sig-v2", map[string]any{
		"role": "user",
		"content": []any{
			map[string]any{"type": "tool_result", "tool_use_id": "toolu_1", "content": "file contents"},
		},
	})
	fpArr1 := FingerprintAnthropicRequest(arrTurn1, "")
	fpArr2 := FingerprintAnthropicRequest(arrTurn2, "")
	fpArr2b := FingerprintAnthropicRequest(arrTurn2DiffSig, "")
	if fpArr1.RootHash() != fpArr2.Prefixes[0].Hash {
		t.Fatalf("array system cch=/cache_control broke prefix continuity")
	}
	if fpArr2.Prefixes[1].Hash != fpArr2b.Prefixes[1].Hash {
		t.Fatalf("thinking signature difference should be ignored in Anthropic fingerprint")
	}

	// Zero-copy 2 MiB base64 image block check.
	bigB64A := strings.Repeat("QUFB", 500000)
	bigB64B := strings.Repeat("QkJC", 500000)
	imgReqA := mustMarshalJSON(t, map[string]any{
		"model": "test-model-qwen", "max_tokens": 64,
		"messages": []any{map[string]any{
			"role": "user",
			"content": []any{
				map[string]any{"type": "text", "text": "describe"},
				map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": bigB64A}},
			},
		}},
	})
	imgReqB := mustMarshalJSON(t, map[string]any{
		"model": "test-model-qwen", "max_tokens": 64,
		"messages": []any{map[string]any{
			"role": "user",
			"content": []any{
				map[string]any{"type": "text", "text": "describe"},
				map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": bigB64B}},
			},
		}},
	})
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	fpImgA := FingerprintAnthropicRequest(imgReqA, "")
	runtime.ReadMemStats(&after)
	if after.TotalAlloc-before.TotalAlloc > 512*1024 {
		t.Fatalf("Anthropic zero-copy scanner allocated too much on 2 MiB image: %d bytes", after.TotalAlloc-before.TotalAlloc)
	}
	fpImgB := FingerprintAnthropicRequest(imgReqB, "")
	if fpImgA.RootHash() == fpImgB.RootHash() {
		t.Fatalf("different Anthropic base64 images produced identical hash")
	}
	if fpImgA.TotalEstTokens < 2000 || fpImgA.TotalEstTokens > 2100 {
		t.Fatalf("expected ~2002 est tokens for Anthropic image, got %d", fpImgA.TotalEstTokens)
	}

	// 2. End-to-end 3-GPU routing: changing cch= stays vram_hot on exact GPU AND rawBody forwarded verbatim!
	tc := newTestCluster(t, func(cfg *Config) {
		cfg.MaxBodyMB = 1
	})

	code1, hdr1, _ := postJSON(t, tc.server.URL+"/v1/messages", arrTurn1, nil)
	if code1 != http.StatusOK || hdr1.Get("X-Seppia-Route") != string(RouteIdleLRU) {
		t.Fatalf("turn 1 unexpected: code=%d route=%s", code1, hdr1.Get("X-Seppia-Route"))
	}
	wk := hdr1.Get("X-Seppia-Worker")
	var targetBackend *mockBackend
	for _, b := range tc.backends {
		if b.name == wk {
			targetBackend = b
		}
	}
	if !bytes.Equal(targetBackend.LastRawBody(), arrTurn1) {
		t.Fatalf("Anthropic turn 1 raw body was mutated!")
	}
	if targetBackend.LastPath() != "/v1/messages" {
		t.Fatalf("expected upstream path /v1/messages, got %q", targetBackend.LastPath())
	}

	// Turn 2 with DIFFERENT cch=9f8e7; MUST hit vram_hot on the exact same GPU AND forward cch=9f8e7; verbatim!
	code2, hdr2, _ := postJSON(t, tc.server.URL+"/v1/messages", arrTurn2, nil)
	if code2 != http.StatusOK || hdr2.Get("X-Seppia-Worker") != wk || hdr2.Get("X-Seppia-Route") != string(RouteVRAMHot) {
		t.Fatalf("turn 2 expected %s/vram_hot despite cch= rotation, got code=%d %s/%s", wk, code2, hdr2.Get("X-Seppia-Worker"), hdr2.Get("X-Seppia-Route"))
	}
	if !bytes.Equal(targetBackend.LastRawBody(), arrTurn2) {
		t.Fatalf("Anthropic turn 2 raw body was mutated (cch= must NOT be altered in forwarded body!)")
	}

	// Verify /messages alias also routes vram_hot and preserves /messages upstream path!
	code3, hdr3, _ := postJSON(t, tc.server.URL+"/messages", arrTurn2DiffSig, nil)
	if code3 != http.StatusOK || hdr3.Get("X-Seppia-Worker") != wk || hdr3.Get("X-Seppia-Route") != string(RouteVRAMHot) {
		t.Fatalf("/messages alias expected %s/vram_hot, got code=%d %s/%s", wk, code3, hdr3.Get("X-Seppia-Worker"), hdr3.Get("X-Seppia-Route"))
	}
	if targetBackend.LastPath() != "/messages" {
		t.Fatalf("expected upstream path /messages, got %q", targetBackend.LastPath())
	}

	// Verify non-SSE Anthropic usage recorded: 3 turns * (200+800=1000 prompt, 800 cached, 24 completion).
	tel := tc.router.TelemetrySnapshot()
	if tel.PromptTokensTotal != 3000 || tel.CachedTokensTotal != 2400 || tel.CompletionTokens != 72 {
		t.Fatalf("unexpected Anthropic non-SSE usage totals: prompt=%d cached=%d comp=%d",
			tel.PromptTokensTotal, tel.CachedTokensTotal, tel.CompletionTokens)
	}

	// Verify router errors on /v1/messages use Anthropic error envelope {"type":"error","error":{"type":...,"message":...}}.
	tooBig := bytes.Repeat([]byte("a"), 1*1024*1024+16)
	code413, _, body413 := postJSON(t, tc.server.URL+"/v1/messages", tooBig, nil)
	if code413 != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413, got %d", code413)
	}
	var anthroErr struct {
		Type  string `json:"type"`
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body413, &anthroErr); err != nil || anthroErr.Type != "error" || anthroErr.Error.Type != "invalid_request_error" {
		t.Fatalf("expected Anthropic error JSON for 413, got: %s", string(body413))
	}

	// All backends unhealthy -> 503 overloaded_error in Anthropic envelope.
	for _, w := range tc.router.workers {
		tc.router.MarkUnhealthy(w, "down")
	}
	code503, _, body503 := postJSON(t, tc.server.URL+"/v1/messages", arrTurn1, nil)
	if code503 != http.StatusServiceUnavailable {
		t.Fatalf("expected 503, got %d", code503)
	}
	if err := json.Unmarshal(body503, &anthroErr); err != nil || anthroErr.Type != "error" || anthroErr.Error.Type != "overloaded_error" {
		t.Fatalf("expected Anthropic overloaded_error JSON for 503, got: %s", string(body503))
	}
}

func TestAnthropicSSE_SSDRestoreSemUsageMessageStopAndErrorSafety(t *testing.T) {
	// --- Part A: ssdRestoreSem held across message_start + ping + empty content_block_start, released on first real delta ---
	tc := newTestCluster(t, func(cfg *Config) {
		cfg.MaxConcurrentSSDRestores = 2
	})
	makeHugeAnthro := func(tag string) []byte {
		return mustMarshalJSON(t, map[string]any{
			"model":      "test-model-qwen",
			"max_tokens": 128,
			"system":     "huge system",
			"messages":   []any{map[string]any{"role": "user", "content": tag + " " + strings.Repeat("abcdefghij", 27000)}},
		})
	}
	hugeBodies := [][]byte{makeHugeAnthro("A0"), makeHugeAnthro("A1"), makeHugeAnthro("A2")}
	for i := 0; i < 3; i++ {
		code, hdr, _ := postJSON(t, tc.server.URL+"/v1/messages", hugeBodies[i], nil)
		if code != http.StatusOK || hdr.Get("X-Seppia-Worker") != fmt.Sprintf("gpu%d", i) {
			t.Fatalf("huge %d placement failed: code=%d worker=%s", i, code, hdr.Get("X-Seppia-Worker"))
		}
	}
	// Evict all 3 huge sessions to ssdParked.
	for i := 0; i < 3; i++ {
		ev := mustMarshalJSON(t, map[string]any{
			"model": "test-model-qwen", "max_tokens": 16,
			"messages": []any{map[string]any{"role": "user", "content": fmt.Sprintf("evict-%d", i)}},
		})
		postJSON(t, tc.server.URL+"/v1/messages", ev, nil)
	}

	var activePrefills, maxObservedPrefills atomic.Int32
	prefillEntered := make([]chan struct{}, 3)
	prefillRelease := make([]chan struct{}, 3)
	decodeRelease := make([]chan struct{}, 3)
	for i := 0; i < 3; i++ {
		idx := i
		prefillEntered[idx] = make(chan struct{}, 2)
		prefillRelease[idx] = make(chan struct{})
		decodeRelease[idx] = make(chan struct{})

		tc.backends[idx].SetAnthropicHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
			cur := activePrefills.Add(1)
			for {
				prev := maxObservedPrefills.Load()
				if cur <= prev || maxObservedPrefills.CompareAndSwap(prev, cur) {
					break
				}
			}
			prefillEntered[idx] <- struct{}{}

			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fl := w.(http.Flusher)

			// Emit message_start + ping + empty text content_block_start BEFORE prefill finishes!
			_, _ = io.WriteString(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_s\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":67500,\"output_tokens\":0,\"cache_read_input_tokens\":0}}}\n\n")
			fl.Flush()
			_, _ = io.WriteString(w, "event: ping\ndata: {\"type\":\"ping\"}\n\n")
			fl.Flush()
			_, _ = io.WriteString(w, "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n")
			fl.Flush()

			select {
			case <-prefillRelease[idx]:
			case <-r.Context().Done():
				activePrefills.Add(-1)
				return
			}
			activePrefills.Add(-1)

			// Real decode delta -> NOW release ssdRestoreSem!
			_, _ = io.WriteString(w, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n")
			fl.Flush()

			select {
			case <-decodeRelease[idx]:
			case <-r.Context().Done():
				return
			}
			_, _ = io.WriteString(w, "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n")
			_, _ = io.WriteString(w, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"input_tokens\":500,\"output_tokens\":10,\"cache_read_input_tokens\":67000}}\n\n")
			_, _ = io.WriteString(w, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
			fl.Flush()
		})
	}

	makeReturn := func(tag, suffix string) []byte {
		return mustMarshalJSON(t, map[string]any{
			"model": "test-model-qwen", "max_tokens": 128, "stream": true,
			"system": "huge system",
			"messages": []any{
				map[string]any{"role": "user", "content": tag + " " + strings.Repeat("abcdefghij", 27000)},
				map[string]any{"role": "assistant", "content": "prior"},
				map[string]any{"role": "user", "content": suffix},
			},
		})
	}

	done0 := make(chan http.Header, 1)
	done1 := make(chan http.Header, 1)
	done2 := make(chan http.Header, 1)
	go func() { _, h, _ := postJSON(t, tc.server.URL+"/v1/messages", makeReturn("A0", "r0"), nil); done0 <- h }()
	go func() { _, h, _ := postJSON(t, tc.server.URL+"/v1/messages", makeReturn("A1", "r1"), nil); done1 <- h }()
	<-prefillEntered[0]
	<-prefillEntered[1]

	go func() { _, h, _ := postJSON(t, tc.server.URL+"/v1/messages", makeReturn("A2", "r2"), nil); done2 <- h }()
	select {
	case <-prefillEntered[2]:
		t.Fatalf("gpu2 entered SSD restore prematurely (message_start/ping released ssdRestoreSem!)")
	case <-time.After(120 * time.Millisecond):
	}

	// Release gpu0's prefill -> first content_block_delta must immediately unblock gpu2!
	close(prefillRelease[0])
	select {
	case <-prefillEntered[2]:
	case <-time.After(2 * time.Second):
		t.Fatalf("gpu2 did not unblock after gpu0 emitted content_block_delta")
	}

	close(prefillRelease[1])
	close(prefillRelease[2])
	close(decodeRelease[0])
	close(decodeRelease[1])
	close(decodeRelease[2])
	<-done0
	<-done1
	<-done2

	if maxObservedPrefills.Load() != 2 {
		t.Fatalf("expected maxObservedPrefills=2, got %d", maxObservedPrefills.Load())
	}

	// --- Part B: Split-chunk usage merge, immediate release on message_stop, and NO vramHot corruption on error/abort ---
	tc2 := newTestCluster(t, nil)
	s1 := mustMarshalJSON(t, map[string]any{
		"model": "test-model-qwen", "max_tokens": 64, "system": "sys",
		"messages": []any{map[string]any{"role": "user", "content": "anchor-anthro " + strings.Repeat("anchor ", 500)}},
	})
	postJSON(t, tc2.server.URL+"/v1/messages", s1, nil)
	postJSON(t, tc2.server.URL+"/v1/messages", mustMarshalJSON(t, map[string]any{"messages": []any{map[string]any{"role": "user", "content": "pin1"}}}), nil)
	postJSON(t, tc2.server.URL+"/v1/messages", mustMarshalJSON(t, map[string]any{"messages": []any{map[string]any{"role": "user", "content": "pin2"}}}), nil)
	origRoot := tc2.router.workers[0].vramHotRoot

	// Intruder 1: early client abort after message_start + ping -> must NOT corrupt gpu0.vramHot!
	tc2.backends[0].SetAnthropicHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl := w.(http.Flusher)
		_, _ = io.WriteString(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_abort\",\"usage\":{\"input_tokens\":1000,\"output_tokens\":0}}}\n\n")
		fl.Flush()
		_, _ = io.WriteString(w, "event: ping\ndata: {\"type\":\"ping\"}\n\n")
		fl.Flush()
		<-r.Context().Done()
	})
	ctxAbort, cancelAbort := context.WithCancel(context.Background())
	intruder1 := mustMarshalJSON(t, map[string]any{
		"model": "test-model-qwen", "stream": true,
		"messages": []any{map[string]any{"role": "user", "content": "abort-anthro " + strings.Repeat("x", 4000)}},
	})
	reqAbort, _ := http.NewRequestWithContext(ctxAbort, http.MethodPost, tc2.server.URL+"/v1/messages", bytes.NewReader(intruder1))
	reqAbort.Header.Set("Content-Type", "application/json")
	respAbort, err := http.DefaultClient.Do(reqAbort)
	if err != nil {
		t.Fatalf("abort Do: %v", err)
	}
	br := bufio.NewReader(respAbort.Body)
	_, _ = br.ReadString('\n')
	cancelAbort()
	respAbort.Body.Close()
	waitUntil(t, time.Second, "gpu0 released after Anthropic abort", func() bool {
		return tc2.router.TelemetrySnapshot().Workers["gpu0"].InFlight == 0
	})
	tc2.router.mu.Lock()
	if tc2.router.workers[0].vramHotRoot != origRoot || tc2.router.workers[0].ssdParked.Len() != 0 {
		tc2.router.mu.Unlock()
		t.Fatalf("Anthropic early abort corrupted vramHot!")
	}
	tc2.router.mu.Unlock()

	// Intruder 2: SSE event: error after message_start + ping -> must NOT corrupt gpu0.vramHot!
	tc2.backends[0].SetAnthropicHandler(func(w http.ResponseWriter, _ *http.Request, _ []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl := w.(http.Flusher)
		_, _ = io.WriteString(w, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_err\",\"usage\":{\"input_tokens\":1000,\"output_tokens\":0}}}\n\n")
		_, _ = io.WriteString(w, "event: ping\ndata: {\"type\":\"ping\"}\n\n")
		_, _ = io.WriteString(w, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"queue timeout\"}}\n\n")
		fl.Flush()
	})
	postJSON(t, tc2.server.URL+"/v1/messages", mustMarshalJSON(t, map[string]any{"messages": []any{map[string]any{"role": "user", "content": "pin1"}}}), nil)
	postJSON(t, tc2.server.URL+"/v1/messages", mustMarshalJSON(t, map[string]any{"messages": []any{map[string]any{"role": "user", "content": "pin2"}}}), nil)
	intruder2 := mustMarshalJSON(t, map[string]any{
		"model": "test-model-qwen", "stream": true,
		"messages": []any{map[string]any{"role": "user", "content": "err-anthro " + strings.Repeat("e", 4000)}},
	})
	_, hErr, _ := postJSON(t, tc2.server.URL+"/v1/messages", intruder2, nil)
	if hErr.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected error intruder on gpu0, got %s", hErr.Get("X-Seppia-Worker"))
	}
	tc2.router.mu.Lock()
	if tc2.router.workers[0].vramHotRoot != origRoot || tc2.router.workers[0].ssdParked.Len() != 0 {
		tc2.router.mu.Unlock()
		t.Fatalf("Anthropic SSE error corrupted vramHot!")
	}
	tc2.router.mu.Unlock()

	// Verify message_start + message_delta usage merge (standard Anthropic style where message_delta
	// only has output_tokens) + immediate release on message_stop while TCP stays open!
	holdEOF := make(chan struct{})
	beforePrompt := tc2.router.TelemetrySnapshot().PromptTokensTotal
	beforeCached := tc2.router.TelemetrySnapshot().CachedTokensTotal
	beforeComp := tc2.router.TelemetrySnapshot().CompletionTokens
	tc2.backends[0].SetAnthropicHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl := w.(http.Flusher)
		chunks := []string{
			"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_ok\",\"usage\":{\"input_tokens\":300,\"cache_read_input_tokens\":700,\"output_tokens\":0}}}\n\n",
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"call_1\",\"name\":\"ls\",\"input\":{}}}\n\n",
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"p\\\":\\\".\\\"}\"}}\n\n",
			"event: message_delta\ndata: {\"type\":\"message_delta\",",
			"\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":55}}\n\n",
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
		}
		for _, c := range chunks {
			_, _ = io.WriteString(w, c)
			fl.Flush()
		}
		select {
		case <-holdEOF:
		case <-r.Context().Done():
		}
	})
	s1Turn2 := mustMarshalJSON(t, map[string]any{
		"model": "test-model-qwen", "stream": true, "system": "sys",
		"messages": []any{
			map[string]any{"role": "user", "content": "anchor-anthro " + strings.Repeat("anchor ", 500)},
			map[string]any{"role": "assistant", "content": "ok"},
			map[string]any{"role": "user", "content": "run tool"},
		},
	})
	reqStop, _ := http.NewRequest(http.MethodPost, tc2.server.URL+"/v1/messages", bytes.NewReader(s1Turn2))
	reqStop.Header.Set("Content-Type", "application/json")
	respStop, err := http.DefaultClient.Do(reqStop)
	if err != nil {
		t.Fatalf("message_stop Do: %v", err)
	}
	sc := bufio.NewScanner(respStop.Body)
	for sc.Scan() {
		if strings.Contains(sc.Text(), `"message_stop"`) {
			break
		}
	}
	// Worker MUST already be released (in_flight == 0) AND usage merged BEFORE holdEOF is closed!
	waitUntil(t, time.Second, "gpu0 released on message_stop with merged usage", func() bool {
		tel := tc2.router.TelemetrySnapshot()
		return tel.Workers["gpu0"].InFlight == 0 &&
			tel.PromptTokensTotal-beforePrompt == 1000 &&
			tel.CachedTokensTotal-beforeCached == 700 &&
			tel.CompletionTokens-beforeComp == 55
	})
	close(holdEOF)
	_, _ = io.Copy(io.Discard, respStop.Body)
	respStop.Body.Close()
}

func TestStatelessTokenCountProxies_AnthropicAndResponsesFailover(t *testing.T) {
	tc := newTestCluster(t, nil)

	// 1. Anthropic /v1/messages/count_tokens fails over past 503 on gpu0 to gpu1 without mutating routing state!
	tc.backends[0].SetCountTokensHandler(func(w http.ResponseWriter, _ *http.Request, _ []byte) {
		writeAnthropicError(w, http.StatusServiceUnavailable, "busy")
	})
	payload := mustMarshalJSON(t, map[string]any{
		"model":    "test-model-qwen",
		"system":   "sys",
		"messages": []any{map[string]any{"role": "user", "content": "count these tokens"}},
	})
	code, hdr, body := postJSON(t, tc.server.URL+"/v1/messages/count_tokens", payload, nil)
	if code != http.StatusOK || hdr.Get("X-Seppia-Worker") != "gpu1" {
		t.Fatalf("count_tokens expected 200 on gpu1 after gpu0 503, got code=%d worker=%s body=%s", code, hdr.Get("X-Seppia-Worker"), string(body))
	}
	if !bytes.Equal(tc.backends[1].LastRawBody(), payload) || tc.backends[1].LastPath() != "/v1/messages/count_tokens" {
		t.Fatalf("count_tokens did not preserve body/path verbatim")
	}
	tel := tc.router.TelemetrySnapshot()
	if tel.TotalRequests != 0 || tel.ActiveSessions != 0 {
		t.Fatalf("stateless count_tokens must not mutate router affinity/request counters: %+v", tel)
	}

	// 2. Responses /v1/responses/input_tokens routes to owning worker when previous_response_id is known,
	//    and fails over cleanly on dead worker when stateless!
	tc.backends[0].SetCountTokensHandler(nil)
	// Create a response on gpu0 and gpu1.
	_, hR0, bR0 := postJSON(t, tc.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{"input": "first session"}), nil)
	_, hR1, bR1 := postJSON(t, tc.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{"input": "second session"}), nil)
	var r0, r1 struct {
		ID string `json:"id"`
	}
	_ = json.Unmarshal(bR0, &r0)
	_ = json.Unmarshal(bR1, &r1)
	if hR0.Get("X-Seppia-Worker") != "gpu0" || hR1.Get("X-Seppia-Worker") != "gpu1" || r1.ID == "" {
		t.Fatalf("unexpected responses setup: w0=%s w1=%s id1=%s", hR0.Get("X-Seppia-Worker"), hR1.Get("X-Seppia-Worker"), r1.ID)
	}

	// input_tokens with previous_response_id owned by gpu1 MUST hit gpu1!
	inTokPin := mustMarshalJSON(t, map[string]any{
		"previous_response_id": r1.ID,
		"input":                "follow-up tokens",
	})
	codeInPin, hdrInPin, _ := postJSON(t, tc.server.URL+"/v1/responses/input_tokens", inTokPin, nil)
	if codeInPin != http.StatusOK || hdrInPin.Get("X-Seppia-Worker") != "gpu1" {
		t.Fatalf("input_tokens with previous_response_id expected gpu1, got code=%d worker=%s", codeInPin, hdrInPin.Get("X-Seppia-Worker"))
	}

	// Kill gpu0 -> stateless /responses/input_tokens fails over to gpu1!
	tc.backends[0].Close()
	codeInFail, hdrInFail, _ := postJSON(t, tc.server.URL+"/responses/input_tokens", mustMarshalJSON(t, map[string]any{"input": "stateless count"}), nil)
	if codeInFail != http.StatusOK || hdrInFail.Get("X-Seppia-Worker") != "gpu1" {
		t.Fatalf("stateless /responses/input_tokens failover expected gpu1, got code=%d worker=%s", codeInFail, hdrInFail.Get("X-Seppia-Worker"))
	}
	if tc.backends[1].LastPath() != "/responses/input_tokens" {
		t.Fatalf("expected /responses/input_tokens preserved, got %q", tc.backends[1].LastPath())
	}
}

func TestResponsesStatelessAndStatefulPinning_GetDeleteAndRestartInvalidation(t *testing.T) {
	// --- Part A: Zero-copy fingerprinting + string->array continuity + RespOwnerLRU eviction ---
	r1Str := mustMarshalJSON(t, map[string]any{
		"instructions": "You are helpful.",
		"input":        "solve alpha problem",
	})
	r2Arr := mustMarshalJSON(t, map[string]any{
		"instructions": "You are helpful.",
		"input": []any{
			map[string]any{"type": "message", "role": "user", "content": "solve alpha problem"},
			map[string]any{"type": "message", "role": "assistant", "content": "here is plan"},
			map[string]any{"type": "function_call", "call_id": "call_1", "name": "run", "arguments": "{\"cmd\":\"ls\"}"},
			map[string]any{"type": "function_call_output", "call_id": "call_1", "output": "ok"},
		},
	})
	fpR1 := FingerprintResponsesRequest(r1Str, "")
	fpR2 := FingerprintResponsesRequest(r2Arr, "")
	if fpR1.RootHash() == "" || fpR1.RootHash() != fpR2.Prefixes[0].Hash {
		t.Fatalf("Responses string turn 1 should match message array turn 2 prefix[0]: h1=%s h2=%s", fpR1.RootHash(), fpR2.Prefixes[0].Hash)
	}

	// Zero-copy 2 MiB input_image check.
	imgRespA := mustMarshalJSON(t, map[string]any{
		"input": []any{map[string]any{
			"type": "message", "role": "user",
			"content": []any{
				map[string]any{"type": "input_text", "text": "check image"},
				map[string]any{"type": "input_image", "image_url": "data:image/png;base64," + strings.Repeat("QUFB", 500000), "detail": "high"},
			},
		}},
	})
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	fpImg := FingerprintResponsesRequest(imgRespA, "")
	runtime.ReadMemStats(&after)
	if after.TotalAlloc-before.TotalAlloc > 512*1024 {
		t.Fatalf("Responses zero-copy scanner allocated too much on 2 MiB image: %d bytes", after.TotalAlloc-before.TotalAlloc)
	}
	if fpImg.TotalEstTokens < 2000 || fpImg.TotalEstTokens > 2100 {
		t.Fatalf("expected ~2003 est tokens for Responses input_image, got %d", fpImg.TotalEstTokens)
	}

	// RespOwnerLRU bounded capacity and DeleteByWorker unit test.
	rlru := NewRespOwnerLRU(3)
	rlru.Put(RespOwnerEntry{RespID: "r1", WorkerName: "gpu0"})
	rlru.Put(RespOwnerEntry{RespID: "r2", WorkerName: "gpu1"})
	rlru.Put(RespOwnerEntry{RespID: "r3", WorkerName: "gpu0"})
	_, _ = rlru.Get("r1") // refresh r1
	rlru.Put(RespOwnerEntry{RespID: "r4", WorkerName: "gpu2"})
	if _, ok := rlru.Peek("r2"); ok {
		t.Fatalf("expected LRU r2 to be evicted")
	}
	if removed := rlru.DeleteByWorker("gpu0"); removed != 2 || rlru.Len() != 1 {
		t.Fatalf("expected DeleteByWorker(gpu0) to remove 2 leaving 1, got removed=%d len=%d", removed, rlru.Len())
	}

	// --- Part B: Stateless 3-GPU spread & vram_hot ---
	tc := newTestCluster(t, func(cfg *Config) {
		cfg.ShortSpillTokens = 8192
		cfg.MaxAffinityQueue = 2
	})
	statelessInputs := []string{
		"stateless-0 " + strings.Repeat("alpha ", 100),
		"stateless-1 " + strings.Repeat("bravo ", 100),
		"stateless-2 " + strings.Repeat("charlie ", 100),
	}
	assigned := make([]string, 3)
	respIDs := make([]string, 3)
	for i := 0; i < 3; i++ {
		body := mustMarshalJSON(t, map[string]any{
			"instructions": "shared instructions",
			"input":        statelessInputs[i],
		})
		code, hdr, raw := postJSON(t, tc.server.URL+"/v1/responses", body, nil)
		if code != http.StatusOK || hdr.Get("X-Seppia-Route") != string(RouteIdleLRU) {
			t.Fatalf("stateless %d turn 1 failed: code=%d route=%s", i, code, hdr.Get("X-Seppia-Route"))
		}
		assigned[i] = hdr.Get("X-Seppia-Worker")
		var rObj struct {
			ID string `json:"id"`
		}
		_ = json.Unmarshal(raw, &rObj)
		respIDs[i] = rObj.ID
	}
	if assigned[0] != "gpu0" || assigned[1] != "gpu1" || assigned[2] != "gpu2" {
		t.Fatalf("expected 3-GPU spread, got %v", assigned)
	}
	// Stateless turn 2 stays vram_hot on same GPU!
	for i := 0; i < 3; i++ {
		body := mustMarshalJSON(t, map[string]any{
			"instructions": "shared instructions",
			"input": []any{
				map[string]any{"type": "message", "role": "user", "content": statelessInputs[i]},
				map[string]any{"type": "message", "role": "assistant", "content": "ok"},
				map[string]any{"type": "message", "role": "user", "content": "next turn"},
			},
		})
		code, hdr, _ := postJSON(t, tc.server.URL+"/v1/responses", body, nil)
		if code != http.StatusOK || hdr.Get("X-Seppia-Worker") != assigned[i] || hdr.Get("X-Seppia-Route") != string(RouteVRAMHot) {
			t.Fatalf("stateless %d turn 2 expected %s/vram_hot, got code=%d %s/%s", i, assigned[i], code, hdr.Get("X-Seppia-Worker"), hdr.Get("X-Seppia-Route"))
		}
	}

	// store: false must NOT register in respOwners!
	ownersBefore := tc.router.TelemetrySnapshot().ResponseOwners
	codeNoStore, _, rawNoStore := postJSON(t, tc.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{
		"instructions": "shared instructions",
		"input":        statelessInputs[1],
		"store":        false,
	}), nil)
	if codeNoStore != http.StatusOK {
		t.Fatalf("store:false failed: %d", codeNoStore)
	}
	var noStoreObj struct {
		ID string `json:"id"`
	}
	_ = json.Unmarshal(rawNoStore, &noStoreObj)
	if tc.router.TelemetrySnapshot().ResponseOwners != ownersBefore {
		t.Fatalf("store:false should not register in respOwners")
	}
	if codeGetNoStore, _, _ := doMethod(t, http.MethodGet, tc.server.URL+"/v1/responses/"+noStoreObj.ID); codeGetNoStore != http.StatusNotFound {
		t.Fatalf("GET on store:false response expected 404, got %d", codeGetNoStore)
	}

	// --- Part C: Stateful previous_response_id HARD-PIN even when gpu0 is BUSY (>=MaxAffinityQueue) + short prompt + preserves vramHotRoot! ---
	tc.router.mu.Lock()
	gpu0OrigRoot := tc.router.workers[0].vramHotRoot
	tc.router.mu.Unlock()

	gpu0Entered := make(chan struct{}, 4)
	gpu0Release := make(chan struct{})
	tc.backends[0].SetResponsesHandler(func(w http.ResponseWriter, r *http.Request, raw []byte) {
		gpu0Entered <- struct{}{}
		select {
		case <-gpu0Release:
		case <-r.Context().Done():
			return
		}
		var reqObj map[string]any
		_ = json.Unmarshal(raw, &reqObj)
		if prevID, _ := reqObj["previous_response_id"].(string); prevID != "" {
			tc.backends[0].mu.Lock()
			_, ok := tc.backends[0].storedResponses[prevID]
			tc.backends[0].mu.Unlock()
			if !ok {
				writeOpenAIError(w, http.StatusNotFound, "missing parent "+prevID)
				return
			}
		}
		tc.backends[0].mu.Lock()
		tc.backends[0].respSeq++
		id := fmt.Sprintf("resp_gpu0_chained_%d", tc.backends[0].respSeq)
		obj := map[string]any{
			"id": id, "object": "response", "status": "completed", "worker": "gpu0",
			"usage": map[string]any{"input_tokens": 1500, "input_tokens_details": map[string]any{"cached_tokens": 1400}, "output_tokens": 20},
		}
		tc.backends[0].storedResponses[id] = obj
		tc.backends[0].mu.Unlock()
		writeJSON(w, http.StatusOK, obj)
	})

	// Occupy gpu0 with 2 concurrent requests (load == MaxAffinityQueue=2) while gpu1/gpu2 are completely IDLE!
	var busyWg sync.WaitGroup
	for i := 0; i < 2; i++ {
		busyWg.Add(1)
		go func() {
			defer busyWg.Done()
			postJSON(t, tc.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{
				"previous_response_id": respIDs[0],
				"input":                "short busy blocker",
			}), nil)
		}()
		<-gpu0Entered
	}

	// 3rd short request with previous_response_id=respIDs[0] while gpu0 has load=2 and gpu1/gpu2 are idle -> MUST HARD-PIN to gpu0/resp_pin!
	pinDone := make(chan struct {
		code int
		hdr  http.Header
		body []byte
	}, 1)
	go func() {
		c, h, b := postJSON(t, tc.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{
			"previous_response_id": respIDs[0],
			"input":                "short pinned delta",
		}), nil)
		pinDone <- struct {
			code int
			hdr  http.Header
			body []byte
		}{c, h, b}
	}()
	<-gpu0Entered // Proves it entered gpu0 (NOT spilled to idle gpu1/gpu2)!

	close(gpu0Release)
	busyWg.Wait()
	pinRes := <-pinDone
	tc.backends[0].SetResponsesHandler(nil)

	if pinRes.code != http.StatusOK || pinRes.hdr.Get("X-Seppia-Worker") != "gpu0" || pinRes.hdr.Get("X-Seppia-Route") != string(RouteRespPin) {
		t.Fatalf("expected hard-pin gpu0/resp_pin even when busy & short, got code=%d %s/%s body=%s",
			pinRes.code, pinRes.hdr.Get("X-Seppia-Worker"), pinRes.hdr.Get("X-Seppia-Route"), string(pinRes.body))
	}
	var chainedObj struct {
		ID string `json:"id"`
	}
	_ = json.Unmarshal(pinRes.body, &chainedObj)
	if chainedObj.ID == "" {
		t.Fatalf("missing chained response ID: %s", string(pinRes.body))
	}

	// Verify gpu0.vramHotRoot was PRESERVED (NOT overwritten by delta turn!) so stateless follow-up still hits gpu0/vram_hot!
	tc.router.mu.Lock()
	gotRootAfterPin := tc.router.workers[0].vramHotRoot
	tc.router.mu.Unlock()
	if gotRootAfterPin != gpu0OrigRoot {
		t.Fatalf("chained resp_pin turn overwrote gpu0 vramHotRoot! got=%s want=%s", gotRootAfterPin, gpu0OrigRoot)
	}
	codeStatelessAfterPin, hdrStatelessAfterPin, _ := postJSON(t, tc.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{
		"instructions": "shared instructions",
		"input": []any{
			map[string]any{"type": "message", "role": "user", "content": statelessInputs[0]},
			map[string]any{"type": "message", "role": "assistant", "content": "ok"},
			map[string]any{"type": "message", "role": "user", "content": "stateless after pin"},
		},
	}), nil)
	if codeStatelessAfterPin != http.StatusOK || hdrStatelessAfterPin.Get("X-Seppia-Worker") != "gpu0" || hdrStatelessAfterPin.Get("X-Seppia-Route") != string(RouteVRAMHot) {
		t.Fatalf("stateless follow-up after resp_pin expected gpu0/vram_hot, got %d %s/%s",
			codeStatelessAfterPin, hdrStatelessAfterPin.Get("X-Seppia-Worker"), hdrStatelessAfterPin.Get("X-Seppia-Route"))
	}

	// Chain Turn 3 off chainedObj.ID via /responses alias -> ALSO hard-pins to gpu0/resp_pin!
	codeT3, hdrT3, _ := postJSON(t, tc.server.URL+"/responses", mustMarshalJSON(t, map[string]any{
		"previous_response_id": chainedObj.ID,
		"input":                "turn 3 chained",
	}), nil)
	if codeT3 != http.StatusOK || hdrT3.Get("X-Seppia-Worker") != "gpu0" || hdrT3.Get("X-Seppia-Route") != string(RouteRespPin) {
		t.Fatalf("turn 3 expected gpu0/resp_pin, got %d %s/%s", codeT3, hdrT3.Get("X-Seppia-Worker"), hdrT3.Get("X-Seppia-Route"))
	}
	if tc.router.TelemetrySnapshot().Routes[RouteRespPin] < 4 {
		t.Fatalf("expected resp_pin route count >= 4, got %d", tc.router.TelemetrySnapshot().Routes[RouteRespPin])
	}

	// If owning gpu0 returns 503 queue full on a resp_pin request, router MUST return 503 (NOT spill to gpu1 for a 404!).
	tc.backends[0].SetResponsesHandler(func(w http.ResponseWriter, _ *http.Request, _ []byte) {
		writeOpenAIError(w, http.StatusServiceUnavailable, "gpu0 queue full")
	})
	codePin503, hdrPin503, _ := postJSON(t, tc.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{
		"previous_response_id": chainedObj.ID,
		"input":                "should not spill on 503",
	}), nil)
	tc.backends[0].SetResponsesHandler(nil)
	if codePin503 != http.StatusServiceUnavailable || hdrPin503.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("pinned 503 expected 503 from gpu0 (no spill), got code=%d worker=%s", codePin503, hdrPin503.Get("X-Seppia-Worker"))
	}

	// --- Part D: GET and DELETE /v1/responses/{id} & /responses/{id} ---
	codeGet, hdrGet, _ := doMethod(t, http.MethodGet, tc.server.URL+"/v1/responses/"+respIDs[0])
	if codeGet != http.StatusOK || hdrGet.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("GET /v1/responses/%s expected 200/gpu0, got %d/%s", respIDs[0], codeGet, hdrGet.Get("X-Seppia-Worker"))
	}
	codeGetAlias, hdrGetAlias, _ := doMethod(t, http.MethodGet, tc.server.URL+"/responses/"+chainedObj.ID)
	if codeGetAlias != http.StatusOK || hdrGetAlias.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("GET /responses/%s expected 200/gpu0, got %d/%s", chainedObj.ID, codeGetAlias, hdrGetAlias.Get("X-Seppia-Worker"))
	}
	if codeMiss, _, _ := doMethod(t, http.MethodGet, tc.server.URL+"/v1/responses/resp_does_not_exist"); codeMiss != http.StatusNotFound {
		t.Fatalf("GET unknown response expected 404, got %d", codeMiss)
	}

	codeDel, hdrDel, _ := doMethod(t, http.MethodDelete, tc.server.URL+"/v1/responses/"+respIDs[0])
	if codeDel != http.StatusOK || hdrDel.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("DELETE /v1/responses/%s expected 200/gpu0, got %d/%s", respIDs[0], codeDel, hdrDel.Get("X-Seppia-Worker"))
	}
	// After DELETE 200, respIDs[0] must be removed from respOwners -> immediate 404!
	if codeAfterDel, _, _ := doMethod(t, http.MethodGet, tc.server.URL+"/v1/responses/"+respIDs[0]); codeAfterDel != http.StatusNotFound {
		t.Fatalf("GET after DELETE expected 404, got %d", codeAfterDel)
	}

	// --- Part E: Worker restart (unhealthy -> healthy) invalidates respOwners for gpu0 ONLY ---
	tc.router.MarkUnhealthy(tc.router.workers[0], "simulated crash")
	// While gpu0 is unhealthy, GET on chainedObj.ID returns 503.
	if codeDown, _, _ := doMethod(t, http.MethodGet, tc.server.URL+"/v1/responses/"+chainedObj.ID); codeDown != http.StatusServiceUnavailable {
		t.Fatalf("GET while owner unhealthy expected 503, got %d", codeDown)
	}
	// Simulate gpu0 restarted (lost in-memory ResponseStore) and recovered on /health probe!
	tc.backends[0].mu.Lock()
	tc.backends[0].storedResponses = make(map[string]map[string]any)
	tc.backends[0].mu.Unlock()
	probeCtx, probeCancel := context.WithTimeout(context.Background(), 2*time.Second)
	tc.router.ProbeAll(probeCtx)
	probeCancel()

	// gpu0's respOwners must have been purged -> GET returns 404!
	if codePostRestart, _, _ := doMethod(t, http.MethodGet, tc.server.URL+"/v1/responses/"+chainedObj.ID); codePostRestart != http.StatusNotFound {
		t.Fatalf("GET after gpu0 restart expected 404 (purged from respOwners), got %d", codePostRestart)
	}
	// POST with old previous_response_id now falls through normal selection -> upstream returns 404 transparently!
	codeStalePost, hdrStalePost, _ := postJSON(t, tc.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{
		"previous_response_id": chainedObj.ID,
		"input":                "stale parent after restart",
	}), nil)
	if codeStalePost != http.StatusNotFound || hdrStalePost.Get("X-Seppia-Route") == string(RouteRespPin) {
		t.Fatalf("stale previous_response_id after restart expected upstream 404 without resp_pin, got code=%d route=%s",
			codeStalePost, hdrStalePost.Get("X-Seppia-Route"))
	}
	// gpu1's respOwners MUST still be intact!
	codeG1, hdrG1, _ := doMethod(t, http.MethodGet, tc.server.URL+"/v1/responses/"+respIDs[1])
	if codeG1 != http.StatusOK || hdrG1.Get("X-Seppia-Worker") != "gpu1" {
		t.Fatalf("gpu1 response should remain intact after gpu0 restart, got %d/%s", codeG1, hdrG1.Get("X-Seppia-Worker"))
	}
}

func TestResponsesSSE_CreatedDeltasCompletedFailedAndSSDRestoreSem(t *testing.T) {
	// --- Part A: ssdRestoreSem held across response.created/in_progress, released on delta; captures resp_..., usage, respOwners, immediate release on response.completed ---
	tc := newTestCluster(t, func(cfg *Config) {
		cfg.MaxConcurrentSSDRestores = 2
	})

	makeHugeResp := func(tag string) []byte {
		return mustMarshalJSON(t, map[string]any{
			"instructions": "huge responses sys",
			"input":        tag + " " + strings.Repeat("abcdefghij", 27000),
		})
	}
	for i := 0; i < 3; i++ {
		code, hdr, _ := postJSON(t, tc.server.URL+"/v1/responses", makeHugeResp(fmt.Sprintf("R%d", i)), nil)
		if code != http.StatusOK || hdr.Get("X-Seppia-Worker") != fmt.Sprintf("gpu%d", i) {
			t.Fatalf("huge resp %d placement failed: %d %s", i, code, hdr.Get("X-Seppia-Worker"))
		}
	}
	// Evict all 3 to ssdParked.
	for i := 0; i < 3; i++ {
		postJSON(t, tc.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{"input": fmt.Sprintf("evict-r-%d", i)}), nil)
	}

	var activePrefills, maxObservedPrefills atomic.Int32
	prefillEntered := make([]chan struct{}, 3)
	prefillRelease := make([]chan struct{}, 3)
	holdEOF := make([]chan struct{}, 3)
	for i := 0; i < 3; i++ {
		idx := i
		prefillEntered[idx] = make(chan struct{}, 2)
		prefillRelease[idx] = make(chan struct{})
		holdEOF[idx] = make(chan struct{})
		tc.backends[idx].SetResponsesHandler(func(w http.ResponseWriter, r *http.Request, _ []byte) {
			cur := activePrefills.Add(1)
			for {
				prev := maxObservedPrefills.Load()
				if cur <= prev || maxObservedPrefills.CompareAndSwap(prev, cur) {
					break
				}
			}
			prefillEntered[idx] <- struct{}{}

			respID := fmt.Sprintf("resp_sse_%d", idx)
			tc.backends[idx].mu.Lock()
			tc.backends[idx].storedResponses[respID] = map[string]any{"id": respID, "object": "response", "status": "completed"}
			tc.backends[idx].mu.Unlock()

			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fl := w.(http.Flusher)

			// Emit response.created + response.in_progress BEFORE prefill finishes!
			_, _ = io.WriteString(w, fmt.Sprintf("event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":%q,\"status\":\"in_progress\",\"error\":null,\"usage\":null}}\n\n", respID))
			_, _ = io.WriteString(w, fmt.Sprintf("event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"sequence_number\":1,\"response\":{\"id\":%q,\"status\":\"in_progress\",\"error\":null,\"usage\":null}}\n\n", respID))
			fl.Flush()

			select {
			case <-prefillRelease[idx]:
			case <-r.Context().Done():
				activePrefills.Add(-1)
				return
			}
			activePrefills.Add(-1)

			// Emit real delta -> releases ssdRestoreSem!
			if idx == 0 {
				_, _ = io.WriteString(w, "event: response.reasoning_text.delta\ndata: {\"type\":\"response.reasoning_text.delta\",\"sequence_number\":2,\"delta\":\"thinking...\"}\n\n")
			} else {
				_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":2,\"delta\":\"hello\"}\n\n")
			}
			fl.Flush()

			// Emit terminal response.completed with usage!
			_, _ = io.WriteString(w, fmt.Sprintf("event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":3,\"response\":{\"id\":%q,\"status\":\"completed\",\"error\":null,\"usage\":{\"input_tokens\":68000,\"input_tokens_details\":{\"cached_tokens\":67500},\"output_tokens\":25,\"total_tokens\":68025}}}\n\n", respID))
			fl.Flush()

			select {
			case <-holdEOF[idx]:
			case <-r.Context().Done():
			}
		})
	}

	makeSSEReturn := func(i int) []byte {
		return mustMarshalJSON(t, map[string]any{
			"stream":       true,
			"instructions": "huge responses sys",
			"input": []any{
				map[string]any{"type": "message", "role": "user", "content": fmt.Sprintf("R%d ", i) + strings.Repeat("abcdefghij", 27000)},
				map[string]any{"type": "message", "role": "assistant", "content": "prior"},
				map[string]any{"type": "message", "role": "user", "content": "continue"},
			},
		})
	}

	streamUntilCompleted := func(body []byte) (*http.Response, error) {
		req, _ := http.NewRequest(http.MethodPost, tc.server.URL+"/v1/responses", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			return nil, err
		}
		sc := bufio.NewScanner(resp.Body)
		for sc.Scan() {
			if strings.Contains(sc.Text(), `"response.completed"`) {
				break
			}
		}
		return resp, nil
	}

	var resp0, resp1, resp2 *http.Response
	done0 := make(chan struct{})
	done1 := make(chan struct{})
	done2 := make(chan struct{})
	go func() { resp0, _ = streamUntilCompleted(makeSSEReturn(0)); close(done0) }()
	go func() { resp1, _ = streamUntilCompleted(makeSSEReturn(1)); close(done1) }()
	<-prefillEntered[0]
	<-prefillEntered[1]

	go func() { resp2, _ = streamUntilCompleted(makeSSEReturn(2)); close(done2) }()
	select {
	case <-prefillEntered[2]:
		t.Fatalf("gpu2 entered SSD restore prematurely (response.created/in_progress released ssdRestoreSem!)")
	case <-time.After(120 * time.Millisecond):
	}

	// Release gpu0's prefill -> reasoning_text.delta unblocks gpu2 AND response.completed immediately releases gpu0 + commits resp_sse_0!
	close(prefillRelease[0])
	select {
	case <-prefillEntered[2]:
	case <-time.After(2 * time.Second):
		t.Fatalf("gpu2 did not unblock after gpu0 emitted reasoning_text.delta")
	}
	<-done0

	// Even while holdEOF[0] is STILL OPEN, gpu0 MUST have in_flight==0 and resp_sse_0 MUST be registered!
	if got := tc.router.TelemetrySnapshot().Workers["gpu0"].InFlight; got != 0 {
		t.Fatalf("expected gpu0 in_flight=0 immediately after response.completed, got %d", got)
	}
	codeGetSSE, hdrGetSSE, _ := doMethod(t, http.MethodGet, tc.server.URL+"/v1/responses/resp_sse_0")
	if codeGetSSE != http.StatusOK || hdrGetSSE.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected immediate GET resp_sse_0 -> 200/gpu0 after response.completed, got %d/%s", codeGetSSE, hdrGetSSE.Get("X-Seppia-Worker"))
	}

	close(prefillRelease[1])
	close(prefillRelease[2])
	<-done1
	<-done2
	for i := 0; i < 3; i++ {
		close(holdEOF[i])
	}
	for _, r := range []*http.Response{resp0, resp1, resp2} {
		if r != nil {
			_, _ = io.Copy(io.Discard, r.Body)
			r.Body.Close()
		}
	}

	if maxObservedPrefills.Load() != 2 {
		t.Fatalf("expected maxObservedPrefills=2, got %d", maxObservedPrefills.Load())
	}

	// Verify SSE usage was recorded for all 3 completed streams.
	tel := tc.router.TelemetrySnapshot()
	if tel.CachedTokensTotal < 3*67500 || tel.CompletionTokens < 3*25 {
		t.Fatalf("expected Responses SSE usage captured, got prompt=%d cached=%d comp=%d",
			tel.PromptTokensTotal, tel.CachedTokensTotal, tel.CompletionTokens)
	}

	// Follow-up chained POST with previous_response_id=resp_sse_0 -> hard-pins to gpu0/resp_pin!
	tc.backends[0].SetResponsesHandler(nil)
	codeChain, hdrChain, _ := postJSON(t, tc.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{
		"previous_response_id": "resp_sse_0",
		"input":                "after sse",
	}), nil)
	if codeChain != http.StatusOK || hdrChain.Get("X-Seppia-Worker") != "gpu0" || hdrChain.Get("X-Seppia-Route") != string(RouteRespPin) {
		t.Fatalf("chained follow-up after SSE expected gpu0/resp_pin, got %d %s/%s", codeChain, hdrChain.Get("X-Seppia-Worker"), hdrChain.Get("X-Seppia-Route"))
	}

	// --- Part B: response.failed must NOT corrupt vramHot or pollute respOwners ---
	tc2 := newTestCluster(t, nil)
	anchor := mustMarshalJSON(t, map[string]any{
		"instructions": "sys",
		"input":        "anchor-resp " + strings.Repeat("anchor ", 500),
	})
	postJSON(t, tc2.server.URL+"/v1/responses", anchor, nil)
	postJSON(t, tc2.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{"input": "p1"}), nil)
	postJSON(t, tc2.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{"input": "p2"}), nil)
	origRoot := tc2.router.workers[0].vramHotRoot

	tc2.backends[0].SetResponsesHandler(func(w http.ResponseWriter, _ *http.Request, _ []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl := w.(http.Flusher)
		_, _ = io.WriteString(w, "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_failed_early\",\"status\":\"in_progress\",\"error\":null}}\n\n")
		_, _ = io.WriteString(w, "event: response.in_progress\ndata: {\"type\":\"response.in_progress\",\"sequence_number\":1,\"response\":{\"id\":\"resp_failed_early\",\"status\":\"in_progress\",\"error\":null}}\n\n")
		_, _ = io.WriteString(w, "event: response.failed\ndata: {\"type\":\"response.failed\",\"sequence_number\":2,\"response\":{\"id\":\"resp_failed_early\",\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":\"boom\"}}}\n\n")
		fl.Flush()
	})
	_, hFail, _ := postJSON(t, tc2.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{
		"stream": true,
		"input":  "failed-intruder " + strings.Repeat("f", 4000),
	}), nil)
	if hFail.Get("X-Seppia-Worker") != "gpu0" {
		t.Fatalf("expected failed intruder on gpu0, got %s", hFail.Get("X-Seppia-Worker"))
	}
	tc2.router.mu.Lock()
	if tc2.router.workers[0].vramHotRoot != origRoot || tc2.router.workers[0].ssdParked.Len() != 0 {
		tc2.router.mu.Unlock()
		t.Fatalf("response.failed corrupted gpu0 vramHot!")
	}
	tc2.router.mu.Unlock()
	if codeGetFail, _, _ := doMethod(t, http.MethodGet, tc2.server.URL+"/v1/responses/resp_failed_early"); codeGetFail != http.StatusNotFound {
		t.Fatalf("failed response must not be registered in respOwners, got %d", codeGetFail)
	}

	// Mid-stream failure AFTER a delta must also clean up respOwners!
	tc2.backends[0].SetResponsesHandler(func(w http.ResponseWriter, _ *http.Request, _ []byte) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		fl := w.(http.Flusher)
		_, _ = io.WriteString(w, "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_failed_mid\",\"status\":\"in_progress\",\"error\":null}}\n\n")
		_, _ = io.WriteString(w, "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":1,\"delta\":\"partial\"}\n\n")
		_, _ = io.WriteString(w, "event: response.failed\ndata: {\"type\":\"response.failed\",\"sequence_number\":2,\"response\":{\"id\":\"resp_failed_mid\",\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":\"oom\"}}}\n\n")
		fl.Flush()
	})
	postJSON(t, tc2.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{"input": "p1"}), nil)
	postJSON(t, tc2.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{"input": "p2"}), nil)
	postJSON(t, tc2.server.URL+"/v1/responses", mustMarshalJSON(t, map[string]any{"stream": true, "input": "mid-fail"}), nil)
	if codeGetMidFail, _, _ := doMethod(t, http.MethodGet, tc2.server.URL+"/v1/responses/resp_failed_mid"); codeGetMidFail != http.StatusNotFound {
		t.Fatalf("mid-stream failed response must be removed from respOwners, got %d", codeGetMidFail)
	}
}

func TestMultiProtocolConcurrentRaceStress(t *testing.T) {
	tc := newTestCluster(t, func(cfg *Config) {
		cfg.HealthInterval = 25 * time.Millisecond
	})
	tc.router.StartHealthLoop()

	var wg sync.WaitGroup
	for g := 0; g < 12; g++ {
		id := g
		wg.Add(1)
		go func() {
			defer wg.Done()
			switch id % 3 {
			case 0: // OpenAI Chat
				msgs := []map[string]any{
					{"role": "system", "content": "sys"},
					{"role": "user", "content": fmt.Sprintf("chat-stress-%d", id)},
				}
				for turn := 0; turn < 3; turn++ {
					if turn > 0 {
						msgs = append(msgs, map[string]any{"role": "assistant", "content": "ok"}, map[string]any{"role": "user", "content": fmt.Sprintf("t%d", turn)})
					}
					code, _, _ := postChat(t, tc.server.URL, buildChatBody(t, msgs, nil, nil), nil)
					if code != http.StatusOK {
						t.Errorf("chat g=%d status=%d", id, code)
					}
				}
			case 1: // Anthropic Messages + count_tokens
				msgs := []any{map[string]any{"role": "user", "content": fmt.Sprintf("anthro-stress-%d", id)}}
				for turn := 0; turn < 3; turn++ {
					cch := fmt.Sprintf("%05x", id*10+turn)
					body := mustMarshalJSON(t, map[string]any{
						"model":      "test-model-qwen",
						"max_tokens": 64,
						"system":     "x-anthropic-billing-header: cc_version=2.1; cch=" + cch + ";sys",
						"messages":   msgs,
					})
					code, _, _ := postJSON(t, tc.server.URL+"/v1/messages", body, nil)
					if code != http.StatusOK {
						t.Errorf("anthro g=%d status=%d", id, code)
					}
					cCode, _, _ := postJSON(t, tc.server.URL+"/v1/messages/count_tokens", body, nil)
					if cCode != http.StatusOK {
						t.Errorf("count_tokens g=%d status=%d", id, cCode)
					}
					msgs = append(msgs, map[string]any{"role": "assistant", "content": "ok"}, map[string]any{"role": "user", "content": fmt.Sprintf("t%d", turn)})
				}
			case 2: // OpenAI Responses stateful chain + GET + input_tokens + DELETE
				var prevID string
				for turn := 0; turn < 3; turn++ {
					req := map[string]any{"input": fmt.Sprintf("resp-stress-%d-%d", id, turn)}
					if prevID != "" {
						req["previous_response_id"] = prevID
					}
					code, _, raw := postJSON(t, tc.server.URL+"/v1/responses", mustMarshalJSON(t, req), nil)
					if code != http.StatusOK {
						t.Errorf("responses g=%d turn=%d status=%d body=%s", id, turn, code, string(raw))
						return
					}
					var obj struct {
						ID string `json:"id"`
					}
					_ = json.Unmarshal(raw, &obj)
					prevID = obj.ID
					if turn == 1 {
						gCode, _, _ := doMethod(t, http.MethodGet, tc.server.URL+"/v1/responses/"+prevID)
						if gCode != http.StatusOK {
							t.Errorf("GET responses/%s status=%d", prevID, gCode)
						}
						iCode, _, _ := postJSON(t, tc.server.URL+"/v1/responses/input_tokens", mustMarshalJSON(t, map[string]any{"previous_response_id": prevID, "input": "cnt"}), nil)
						if iCode != http.StatusOK {
							t.Errorf("input_tokens status=%d", iCode)
						}
					}
				}
				if prevID != "" {
					dCode, _, _ := doMethod(t, http.MethodDelete, tc.server.URL+"/v1/responses/"+prevID)
					if dCode != http.StatusOK {
						t.Errorf("DELETE responses/%s status=%d", prevID, dCode)
					}
				}
			}
		}()
	}
	wg.Wait()

	tel := tc.router.TelemetrySnapshot()
	if tel.TotalRequests != 36 {
		t.Fatalf("expected 36 inference requests, got %d", tel.TotalRequests)
	}
	for name, wv := range tel.Workers {
		if wv.InFlight != 0 {
			t.Fatalf("worker %s leaked in_flight=%d", name, wv.InFlight)
		}
	}
}
