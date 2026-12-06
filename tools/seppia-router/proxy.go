package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"strings"
	"sync"
	"syscall"
	"time"
)

type Proxy struct {
	router      *Router
	cfg         Config
	client      *http.Client
	statsClient *http.Client
	logger      *log.Logger
	maxBody     int64
}

func NewProxy(router *Router, cfg Config, logger *log.Logger) *Proxy {
	respHeaderTimeout := time.Duration(0)
	if cfg.RequestTimeout > 0 {
		respHeaderTimeout = cfg.RequestTimeout
	}

	transport := &http.Transport{
		Proxy: nil,
		DialContext: (&net.Dialer{
			Timeout:   5 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ForceAttemptHTTP2:     false,
		MaxIdleConns:          128,
		MaxIdleConnsPerHost:   32,
		IdleConnTimeout:       4 * time.Second,
		ResponseHeaderTimeout: respHeaderTimeout,
		ExpectContinueTimeout: 1 * time.Second,
		DisableCompression:    true,
	}

	statsTransport := &http.Transport{
		Proxy: nil,
		DialContext: (&net.Dialer{
			Timeout: 1 * time.Second,
		}).DialContext,
		MaxIdleConns:        32,
		MaxIdleConnsPerHost: 4,
		IdleConnTimeout:     60 * time.Second,
		DisableCompression:  true,
	}

	maxBodyMB := cfg.MaxBodyMB
	if maxBodyMB <= 0 {
		maxBodyMB = 256
	}

	return &Proxy{
		router: router,
		cfg:    cfg,
		client: &http.Client{
			Transport: transport,
		},
		statsClient: &http.Client{
			Transport: statsTransport,
			Timeout:   2 * time.Second,
		},
		logger:  logger,
		maxBody: int64(maxBodyMB) * 1024 * 1024,
	}
}

func (p *Proxy) CloseIdleConnections() {
	p.client.CloseIdleConnections()
	p.statsClient.CloseIdleConnections()
}

func normalizePath(raw string) string {
	path := raw
	for len(path) > 1 && strings.HasSuffix(path, "/") {
		path = path[:len(path)-1]
	}
	return path
}

func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	path := normalizePath(r.URL.Path)

	switch r.Method {
	case http.MethodPost:
		if path == "/v1/chat/completions" {
			p.handleChatCompletions(w, r)
			return
		}
		writeOpenAIError(w, http.StatusNotFound, "no route for POST "+path)
	case http.MethodGet:
		switch {
		case path == "/health":
			p.handleHealth(w, r)
		case path == "/v1/stats":
			p.handleStats(w, r)
		case path == "/v1/models" || strings.HasPrefix(path, "/v1/models/"):
			p.proxyToFirstHealthy(w, r)
		case path == "/v1/logs" || path == "/" || path == "/index.html":
			p.proxyToFirstHealthy(w, r)
		default:
			writeOpenAIError(w, http.StatusNotFound, "no route for GET "+path)
		}
	default:
		writeOpenAIError(w, http.StatusMethodNotAllowed, "method not allowed: "+r.Method)
	}
}

func (p *Proxy) handleHealth(w http.ResponseWriter, _ *http.Request) {
	snap := p.router.HealthSnapshot()
	status := http.StatusOK
	if snap.HealthyWorkers == 0 {
		status = http.StatusServiceUnavailable
	}
	writeJSON(w, status, snap)
}

func (p *Proxy) handleStats(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()

	healthy := p.router.HealthyWorkers()
	workerStats := make(map[string]json.RawMessage, len(healthy))
	var mu sync.Mutex
	var wg sync.WaitGroup

	for _, worker := range healthy {
		wg.Add(1)
		go func(wk *Worker) {
			defer wg.Done()
			raw := p.fetchWorkerStats(ctx, wk)
			mu.Lock()
			workerStats[wk.Name] = raw
			mu.Unlock()
		}(worker)
	}
	wg.Wait()

	payload := struct {
		Workers map[string]json.RawMessage `json:"workers"`
		Router  RouterTelemetry            `json:"router"`
	}{
		Workers: workerStats,
		Router:  p.router.TelemetrySnapshot(),
	}
	writeJSON(w, http.StatusOK, payload)
}

func (p *Proxy) fetchWorkerStats(ctx context.Context, wk *Worker) json.RawMessage {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, wk.BaseURL+"/v1/stats", nil)
	if err != nil {
		return marshalErrorRaw(err.Error())
	}
	resp, err := p.statsClient.Do(req)
	if err != nil {
		return marshalErrorRaw(err.Error())
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
	if err != nil {
		return marshalErrorRaw(err.Error())
	}
	if resp.StatusCode != http.StatusOK {
		return marshalErrorRaw(fmt.Sprintf("upstream status %d", resp.StatusCode))
	}
	trimmed := bytes.TrimSpace(body)
	if !json.Valid(trimmed) {
		return marshalErrorRaw("invalid upstream json")
	}
	return json.RawMessage(trimmed)
}

func marshalErrorRaw(msg string) json.RawMessage {
	b, _ := json.Marshal(map[string]string{"error": msg})
	return json.RawMessage(b)
}

func (p *Proxy) proxyToFirstHealthy(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
	defer cancel()

	maxAttempts := p.router.WorkerCount()
	if maxAttempts < 1 {
		maxAttempts = 1
	}
	excluded := make(map[string]bool, maxAttempts)

	var (
		wk      *Worker
		resp    *http.Response
		lastErr error
	)
	for attempt := 0; attempt < maxAttempts; attempt++ {
		wk = p.router.FirstHealthyWorkerExcluding(excluded)
		if wk == nil {
			if lastErr != nil {
				writeOpenAIError(w, http.StatusBadGateway, "upstream request failed: "+lastErr.Error())
				return
			}
			writeOpenAIError(w, http.StatusServiceUnavailable, "no healthy backend workers available")
			return
		}
		targetURL := wk.BaseURL + r.URL.RequestURI()
		upReq, err := http.NewRequestWithContext(ctx, r.Method, targetURL, nil)
		if err != nil {
			writeOpenAIError(w, http.StatusBadGateway, err.Error())
			return
		}
		copyRequestHeaders(upReq.Header, r.Header)

		var doErr error
		resp, doErr = p.client.Do(upReq)
		if doErr == nil {
			break
		}
		if r.Context().Err() != nil {
			p.router.RecordClientCancel()
			return
		}
		lastErr = doErr
		if isDialConnectError(doErr) {
			p.router.MarkUnhealthy(wk, doErr.Error())
			excluded[wk.Name] = true
			continue
		}
		writeOpenAIError(w, http.StatusBadGateway, "upstream request failed: "+doErr.Error())
		return
	}
	if resp == nil {
		if lastErr != nil {
			writeOpenAIError(w, http.StatusBadGateway, "upstream request failed: "+lastErr.Error())
			return
		}
		writeOpenAIError(w, http.StatusServiceUnavailable, "no healthy backend workers available")
		return
	}
	defer resp.Body.Close()

	copyResponseHeaders(w.Header(), resp.Header)
	w.Header().Set("X-Seppia-Worker", wk.Name)
	w.WriteHeader(resp.StatusCode)
	_, _ = io.Copy(w, resp.Body)
}

func (p *Proxy) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	rawBody, err := readBoundedBody(r, p.maxBody)
	if err != nil {
		if errors.Is(err, errBodyTooLarge) {
			writeOpenAIError(w, http.StatusRequestEntityTooLarge,
				fmt.Sprintf("request body exceeds limit of %d MB", p.cfg.MaxBodyMB))
			return
		}
		if r.Context().Err() != nil {
			p.router.RecordClientCancel()
			return
		}
		writeOpenAIError(w, http.StatusBadRequest, "failed to read request body: "+err.Error())
		return
	}

	fp := FingerprintRequest(rawBody, r.Header.Get("X-Session-ID"))

	reqCtx := r.Context()
	if p.cfg.RequestTimeout > 0 {
		var cancel context.CancelFunc
		reqCtx, cancel = context.WithTimeout(r.Context(), p.cfg.RequestTimeout)
		defer cancel()
	}

	maxAttempts := p.router.WorkerCount()
	if maxAttempts < 1 {
		maxAttempts = 1
	}
	excluded := make(map[string]bool, maxAttempts)

	// Panic-safe resource guards for the active attempt & stream.
	var (
		activeWorker     *Worker
		activeSemRelease func()
	)
	releaseSem := func() {
		if activeSemRelease != nil {
			fn := activeSemRelease
			activeSemRelease = nil
			fn()
		}
	}
	releaseWorker := func() {
		if activeWorker != nil {
			wk := activeWorker
			activeWorker = nil
			p.router.Release(wk)
		}
	}
	releaseReservation := func() {
		if activeWorker != nil {
			wk := activeWorker
			activeWorker = nil
			p.router.ReleaseReservation(wk)
		}
	}
	defer func() {
		releaseSem()
		releaseWorker()
	}()

	var (
		sel           Selection
		resp          *http.Response
		saw503        bool
		last503Header http.Header
		last503Body   []byte
		last503Worker string
	)

	for attempt := 0; attempt < maxAttempts; attempt++ {
		var selErr error
		sel, selErr = p.router.Select(fp, excluded)
		if selErr != nil {
			break
		}
		activeWorker = sel.Worker

		// P1-4: Only gate idle SSD-parked restores (>=64K); never hold inFlight while blocked on sem.
		if needsSSDRestoreSlot(sel) {
			if rel, ok := p.router.TryAcquireSSDRestore(); ok {
				activeSemRelease = rel
			} else {
				releaseReservation()
				rel, semErr := p.router.AcquireSSDRestore(reqCtx)
				if semErr != nil {
					if r.Context().Err() != nil {
						p.router.RecordClientCancel()
						return
					}
					writeOpenAIError(w, http.StatusGatewayTimeout, "timed out waiting for SSD restore slot")
					return
				}
				activeSemRelease = rel

				sel, selErr = p.router.Select(fp, excluded)
				if selErr != nil {
					releaseSem()
					break
				}
				activeWorker = sel.Worker
				if !needsSSDRestoreSlot(sel) {
					releaseSem()
				}
			}
		}

		upReq, reqErr := p.buildUpstreamChatRequest(reqCtx, sel.Worker, r.Header, rawBody)
		if reqErr != nil {
			releaseSem()
			releaseWorker()
			writeOpenAIError(w, http.StatusInternalServerError, reqErr.Error())
			return
		}

		var doErr error
		resp, doErr = p.client.Do(upReq)
		if doErr != nil {
			releaseSem()
			wk := activeWorker
			releaseWorker()

			if r.Context().Err() != nil {
				p.router.RecordClientCancel()
				return
			}
			if isDialConnectError(doErr) {
				p.router.MarkUnhealthy(wk, doErr.Error())
				excluded[wk.Name] = true
				continue
			}
			if errors.Is(doErr, context.DeadlineExceeded) {
				writeOpenAIError(w, http.StatusGatewayTimeout, "upstream request timed out")
				return
			}
			writeOpenAIError(w, http.StatusBadGateway, "upstream request failed: "+doErr.Error())
			return
		}

		// P1-3: Retry on backend 503 (seppia queue full) across remaining healthy workers.
		if resp.StatusCode == http.StatusServiceUnavailable {
			saw503 = true
			last503Header = resp.Header.Clone()
			last503Worker = activeWorker.Name
			last503Body, _ = io.ReadAll(io.LimitReader(resp.Body, 64*1024))
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			resp = nil

			releaseSem()
			wk := activeWorker
			releaseWorker()
			excluded[wk.Name] = true
			continue
		}

		if attempt > 0 {
			sel.Route = RouteFailover
		}

		// P1-2: Release large request body immediately for GC now that retries are finished.
		rawBody = nil
		upReq.Body = nil
		upReq.GetBody = nil
		resp.Request = nil
		break
	}

	if resp == nil {
		if saw503 {
			copyResponseHeaders(w.Header(), last503Header)
			if last503Worker != "" {
				w.Header().Set("X-Seppia-Worker", last503Worker)
			}
			w.WriteHeader(http.StatusServiceUnavailable)
			if len(last503Body) > 0 {
				_, _ = w.Write(last503Body)
			} else {
				_, _ = w.Write([]byte(`{"error":{"message":"all healthy backends returned 503 queue full","type":"server_busy","param":null,"code":503}}`))
			}
			return
		}
		writeOpenAIError(w, http.StatusServiceUnavailable, "no healthy backend workers available")
		return
	}
	defer resp.Body.Close()

	p.router.RecordRoute(sel.Route)

	acceptedOK := resp.StatusCode >= 200 && resp.StatusCode < 300
	isSSE := strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream")
	if !isSSE {
		p.finishNonStreamResponse(w, r, resp, sel, fp, acceptedOK, releaseSem, releaseWorker)
		return
	}

	// P0-3: Do NOT promote vramHot on raw SSE 200 headers because seppia returns 200 upon
	// queue admission before running. Wait for first real decode frame without SSE error.
	copyResponseHeaders(w.Header(), resp.Header)
	w.Header().Set("X-Seppia-Worker", sel.Worker.Name)
	w.Header().Set("X-Seppia-Route", string(sel.Route))
	w.WriteHeader(resp.StatusCode)

	flusher, canFlush := w.(http.Flusher)
	if canFlush {
		flusher.Flush()
	}

	insp := newSSEInspector()
	committed := false
	usageRecorded := false
	clientAborted := false

	buf := make([]byte, 32*1024)
	for {
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			chunk := buf[:n]
			if _, writeErr := w.Write(chunk); writeErr != nil {
				clientAborted = true
				break
			}
			if canFlush {
				flusher.Flush()
			}
			insp.Feed(chunk)

			// P0-1: Hold ssdRestoreSem until first real decode token (or error / [DONE]),
			// ignoring seppia's immediate empty role frame and ": keep-alive" heartbeats.
			if insp.SawRealDecode() || insp.SawSSEError() || insp.SawDone() {
				releaseSem()
			}
			if acceptedOK && insp.SawRealDecode() && !insp.SawSSEError() && !committed {
				p.router.CommitSession(sel.Worker, fp)
				committed = true
			}
			if !usageRecorded {
				if u, ok := insp.TakeUsage(); ok {
					p.router.RecordUsage(u.promptTokens, u.cachedTokens, u.completionTokens)
					usageRecorded = true
				}
			}
			// P2-3: Release worker immediately upon flushing [DONE], before waiting for TCP EOF.
			if insp.SawDone() {
				releaseWorker()
			}
		}
		if readErr != nil {
			if !errors.Is(readErr, io.EOF) && r.Context().Err() != nil {
				clientAborted = true
			}
			break
		}
	}

	insp.Finalize()
	releaseSem()

	if !usageRecorded {
		if u, ok := insp.TakeUsage(); ok {
			p.router.RecordUsage(u.promptTokens, u.cachedTokens, u.completionTokens)
		}
	}
	if acceptedOK && insp.SawRealDecode() && !insp.SawSSEError() && !committed {
		p.router.CommitSession(sel.Worker, fp)
	}
	if clientAborted || r.Context().Err() != nil {
		p.router.RecordClientCancel()
	}
}

func (p *Proxy) finishNonStreamResponse(
	w http.ResponseWriter,
	r *http.Request,
	resp *http.Response,
	sel Selection,
	fp Fingerprint,
	acceptedOK bool,
	releaseSem func(),
	releaseWorker func(),
) {
	releaseSem()

	head, err := io.ReadAll(io.LimitReader(resp.Body, maxNonStreamSniffBytes+1))
	if err != nil {
		if r.Context().Err() != nil {
			p.router.RecordClientCancel()
			return
		}
		writeOpenAIError(w, http.StatusBadGateway, "upstream read failed: "+err.Error())
		return
	}

	if len(head) <= maxNonStreamSniffBytes {
		if bytes.Contains(head, []byte(`"usage"`)) {
			if u, ok := extractUsageJSON(head); ok {
				p.router.RecordUsage(u.promptTokens, u.cachedTokens, u.completionTokens)
			}
		}
		if acceptedOK {
			p.router.CommitSession(sel.Worker, fp)
		}
		// Release worker slot before writing the complete body so a client's immediate
		// follow-up request never observes stale in_flight or uncommitted state.
		releaseWorker()

		copyResponseHeaders(w.Header(), resp.Header)
		w.Header().Set("X-Seppia-Worker", sel.Worker.Name)
		w.Header().Set("X-Seppia-Route", string(sel.Route))
		w.WriteHeader(resp.StatusCode)
		if len(head) > 0 {
			if _, werr := w.Write(head); werr != nil && r.Context().Err() != nil {
				p.router.RecordClientCancel()
			}
		}
		return
	}

	// Oversized non-SSE response (>2 MiB): stream remaining bytes without Content-Length.
	copyResponseHeaders(w.Header(), resp.Header)
	w.Header().Del("Content-Length")
	w.Header().Set("X-Seppia-Worker", sel.Worker.Name)
	w.Header().Set("X-Seppia-Route", string(sel.Route))
	w.WriteHeader(resp.StatusCode)
	if _, werr := w.Write(head); werr != nil {
		if r.Context().Err() != nil {
			p.router.RecordClientCancel()
		}
		return
	}
	if _, cerr := io.Copy(w, resp.Body); cerr != nil && r.Context().Err() != nil {
		p.router.RecordClientCancel()
	}
	if acceptedOK {
		p.router.CommitSession(sel.Worker, fp)
	}
}

// needsSSDRestoreSlot gates only idle SSD-parked restores (>=64K est tokens),
// avoiding Head-Of-Line blocking on busy RouteSSDParkedWait workers.
func needsSSDRestoreSlot(sel Selection) bool {
	return sel.Route == RouteSSDParked && sel.MatchedTokens >= ssdRestoreMinTokens
}

func (p *Proxy) buildUpstreamChatRequest(ctx context.Context, wk *Worker, srcHdr http.Header, rawBody []byte) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, wk.BaseURL+"/v1/chat/completions", bytes.NewReader(rawBody))
	if err != nil {
		return nil, err
	}
	copyRequestHeaders(req.Header, srcHdr)
	if req.Header.Get("Content-Type") == "" {
		req.Header.Set("Content-Type", "application/json")
	}
	req.ContentLength = int64(len(rawBody))
	return req, nil
}

var errBodyTooLarge = errors.New("request body too large")

func readBoundedBody(r *http.Request, maxBytes int64) ([]byte, error) {
	defer r.Body.Close()
	if r.ContentLength > maxBytes {
		return nil, errBodyTooLarge
	}

	if r.ContentLength > 0 {
		maxInt := int64(^uint(0) >> 1)
		prealloc := r.ContentLength
		if prealloc <= maxInt-bytes.MinRead-1 {
			prealloc += bytes.MinRead + 1
		}
		buf := bytes.NewBuffer(make([]byte, 0, prealloc))
		limited := io.LimitReader(r.Body, maxBytes+1)
		n, err := buf.ReadFrom(limited)
		if err != nil {
			return nil, err
		}
		if n > maxBytes {
			return nil, errBodyTooLarge
		}
		return buf.Bytes(), nil
	}

	limited := io.LimitReader(r.Body, maxBytes+1)
	data, err := io.ReadAll(limited)
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxBytes {
		return nil, errBodyTooLarge
	}
	return data, nil
}

func isDialConnectError(err error) bool {
	if err == nil {
		return false
	}
	var opErr *net.OpError
	if errors.As(err, &opErr) {
		if opErr.Op == "dial" {
			return true
		}
	}
	if errors.Is(err, syscall.ECONNREFUSED) {
		return true
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "connection refused") ||
		strings.Contains(msg, "no such host") ||
		strings.Contains(msg, "network is unreachable") ||
		strings.Contains(msg, "connectex:")
}

var hopByHopHeaders = map[string]bool{
	"Connection":          true,
	"Keep-Alive":          true,
	"Proxy-Authenticate":  true,
	"Proxy-Authorization": true,
	"Te":                  true,
	"Trailers":            true,
	"Transfer-Encoding":   true,
	"Upgrade":             true,
}

func dynamicConnectionHeaders(src http.Header) map[string]bool {
	vals := src.Values("Connection")
	if len(vals) == 0 {
		return nil
	}
	skip := make(map[string]bool)
	for _, v := range vals {
		for _, tok := range strings.Split(v, ",") {
			if name := strings.TrimSpace(tok); name != "" {
				skip[http.CanonicalHeaderKey(name)] = true
			}
		}
	}
	return skip
}

func copyRequestHeaders(dst, src http.Header) {
	dynSkip := dynamicConnectionHeaders(src)
	for k, vals := range src {
		ck := http.CanonicalHeaderKey(k)
		if hopByHopHeaders[ck] || dynSkip[ck] || ck == "Host" || ck == "Content-Length" || ck == "Accept-Encoding" || ck == "Expect" {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}

func copyResponseHeaders(dst, src http.Header) {
	dynSkip := dynamicConnectionHeaders(src)
	for k, vals := range src {
		ck := http.CanonicalHeaderKey(k)
		if hopByHopHeaders[ck] || dynSkip[ck] {
			continue
		}
		for _, v := range vals {
			dst.Add(k, v)
		}
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":{"message":"json encode error","type":"server_error","param":null,"code":500}}`))
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(b)
}

func writeOpenAIError(w http.ResponseWriter, status int, message string) {
	kind := "server_error"
	switch status {
	case http.StatusBadRequest, http.StatusRequestEntityTooLarge:
		kind = "invalid_request_error"
	case http.StatusNotFound:
		kind = "not_found_error"
	case http.StatusServiceUnavailable:
		kind = "server_busy"
	case http.StatusGatewayTimeout:
		kind = "timeout_error"
	}
	body := map[string]any{
		"error": map[string]any{
			"message": message,
			"type":    kind,
			"param":   nil,
			"code":    status,
		},
	}
	writeJSON(w, status, body)
}

type parsedUsage struct {
	promptTokens     int
	cachedTokens     int
	completionTokens int
}

type usageEnvelope struct {
	Usage *usageFields `json:"usage"`
}

type usageFields struct {
	PromptTokens         int  `json:"prompt_tokens"`
	CompletionTokens     int  `json:"completion_tokens"`
	PromptCacheHitTokens *int `json:"prompt_cache_hit_tokens"`
	PromptTokensDetails  *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

type sseProbeFrame struct {
	Error   json.RawMessage `json:"error"`
	Choices []struct {
		Delta struct {
			Content          string          `json:"content"`
			ReasoningContent string          `json:"reasoning_content"`
			ToolCalls        json.RawMessage `json:"tool_calls"`
		} `json:"delta"`
		FinishReason json.RawMessage `json:"finish_reason"`
	} `json:"choices"`
	Usage *usageFields `json:"usage"`
}

const maxNonStreamSniffBytes = 2 * 1024 * 1024

// sseInspector passively inspects SSE frames across arbitrary TCP chunk boundaries
// to detect real decode events, SSE error frames, [DONE], and usage telemetry.
type sseInspector struct {
	lineBuf       bytes.Buffer
	sawRealDecode bool
	sawSSEError   bool
	sawDone       bool
	hasUsage      bool
	usage         parsedUsage
}

func newSSEInspector() *sseInspector {
	return &sseInspector{}
}

func (s *sseInspector) SawRealDecode() bool { return s.sawRealDecode }
func (s *sseInspector) SawSSEError() bool   { return s.sawSSEError }
func (s *sseInspector) SawDone() bool       { return s.sawDone }

func (s *sseInspector) Feed(chunk []byte) {
	for len(chunk) > 0 {
		idx := bytes.IndexByte(chunk, '\n')
		if idx < 0 {
			if s.lineBuf.Len()+len(chunk) <= maxNonStreamSniffBytes {
				_, _ = s.lineBuf.Write(chunk)
			}
			return
		}
		if s.lineBuf.Len() > 0 {
			_, _ = s.lineBuf.Write(chunk[:idx])
			s.parseSSELine(s.lineBuf.Bytes())
			s.lineBuf.Reset()
		} else {
			s.parseSSELine(chunk[:idx])
		}
		chunk = chunk[idx+1:]
	}
}

func (s *sseInspector) Finalize() {
	if s.lineBuf.Len() > 0 {
		s.parseSSELine(s.lineBuf.Bytes())
		s.lineBuf.Reset()
	}
}

func (s *sseInspector) TakeUsage() (parsedUsage, bool) {
	if !s.hasUsage {
		return parsedUsage{}, false
	}
	u := s.usage
	s.hasUsage = false
	return u, true
}

func (s *sseInspector) parseSSELine(line []byte) {
	line = bytes.TrimSpace(line)
	if len(line) == 0 || line[0] == ':' {
		// Ignore blank lines and ": keep-alive" comments.
		return
	}
	if !bytes.HasPrefix(line, []byte("data:")) {
		return
	}
	payload := bytes.TrimSpace(line[len("data:"):])
	if len(payload) == 0 {
		return
	}
	if bytes.Equal(payload, []byte("[DONE]")) {
		s.sawDone = true
		return
	}

	// Fast path once real decode has already started: only decode lines that may contain usage or error.
	if s.sawRealDecode {
		maybeUsage := bytes.Contains(payload, []byte(`"usage"`)) &&
			!bytes.Contains(payload, []byte(`"usage":null`)) &&
			!bytes.Contains(payload, []byte(`"usage": null`))
		maybeError := bytes.Contains(payload, []byte(`"error"`))
		if !maybeUsage && !maybeError {
			return
		}
	}

	var frame sseProbeFrame
	if err := json.Unmarshal(payload, &frame); err != nil {
		return
	}
	if isNonNullJSON(frame.Error) {
		s.sawSSEError = true
	}
	if !s.sawRealDecode {
		for i := range frame.Choices {
			c := &frame.Choices[i]
			if c.Delta.Content != "" ||
				c.Delta.ReasoningContent != "" ||
				!isEmptyJSONListOrNull(c.Delta.ToolCalls) ||
				isNonNullJSON(c.FinishReason) {
				s.sawRealDecode = true
				break
			}
		}
	}
	if frame.Usage != nil {
		if u, ok := normalizeUsageFields(frame.Usage); ok {
			s.usage = u
			s.hasUsage = true
		}
	}
}

func extractUsageJSON(raw []byte) (parsedUsage, bool) {
	var env usageEnvelope
	if err := json.Unmarshal(raw, &env); err != nil || env.Usage == nil {
		return parsedUsage{}, false
	}
	return normalizeUsageFields(env.Usage)
}

func normalizeUsageFields(u *usageFields) (parsedUsage, bool) {
	cached := 0
	if u.PromptCacheHitTokens != nil {
		cached = *u.PromptCacheHitTokens
	} else if u.PromptTokensDetails != nil {
		cached = u.PromptTokensDetails.CachedTokens
	}
	if u.PromptTokens == 0 && u.CompletionTokens == 0 && cached == 0 {
		return parsedUsage{}, false
	}
	return parsedUsage{
		promptTokens:     u.PromptTokens,
		cachedTokens:     cached,
		completionTokens: u.CompletionTokens,
	}, true
}
