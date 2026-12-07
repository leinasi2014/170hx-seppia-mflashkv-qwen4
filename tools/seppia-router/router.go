package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"sync"
	"sync/atomic"
	"time"
)

const ssdRestoreMinTokens = 65536

var (
	ErrNoHealthyWorkers         = errors.New("no healthy backend workers available")
	ErrResponseOwnerUnavailable = errors.New("response owner worker is unavailable")
)

type BackendConfig struct {
	Name string
	URL  string
}

type Config struct {
	Listen                   string
	Backends                 []BackendConfig
	StateFile                string
	ShortSpillTokens         int
	LongAffinityTokens       int
	MaxAffinityQueue         int
	MaxConcurrentSSDRestores int
	MaxBodyMB                int
	HealthInterval           time.Duration
	RequestTimeout           time.Duration
	MaxPrefixesPerWorker     int
	MaxResponseOwners        int
}

func DefaultConfig() Config {
	return Config{
		Listen:                   "0.0.0.0:8099",
		ShortSpillTokens:         8192,
		LongAffinityTokens:       16384,
		MaxAffinityQueue:         2,
		MaxConcurrentSSDRestores: 2,
		MaxBodyMB:                256,
		HealthInterval:           1 * time.Second,
		RequestTimeout:           0, // 0 = unlimited total streaming duration
		MaxPrefixesPerWorker:     2048,
		MaxResponseOwners:        2048,
	}
}

type Selection struct {
	Worker        *Worker
	Route         RouteReason
	MatchedTokens int
}

type Router struct {
	cfg       Config
	startedAt time.Time
	logger    *log.Logger

	mu         sync.Mutex
	workers    []*Worker
	seq        uint64
	respOwners *RespOwnerLRU

	// Telemetry (protected by mu except active atomic):
	totalRequests         uint64
	routeCounts           map[RouteReason]uint64
	promptTokensTotal     uint64
	cachedTokensTotal     uint64
	completionTokensTotal uint64
	ssdRestoresTotal      uint64
	clientCancels         uint64
	ssdRestoresActive     atomic.Int64

	ssdRestoreSem chan struct{}
	healthClient  *http.Client

	saveMu   sync.Mutex
	saveCh   chan struct{}
	saveWg   sync.WaitGroup
	healthWg sync.WaitGroup
	stopCh   chan struct{}
	stopOnce sync.Once
}

func NewRouter(cfg Config, logger *log.Logger) (*Router, error) {
	if len(cfg.Backends) == 0 {
		return nil, errors.New("at least one backend is required")
	}
	if cfg.MaxPrefixesPerWorker <= 0 {
		cfg.MaxPrefixesPerWorker = 2048
	}
	if cfg.MaxResponseOwners <= 0 {
		cfg.MaxResponseOwners = 2048
	}
	if cfg.MaxAffinityQueue <= 0 {
		cfg.MaxAffinityQueue = 2
	}
	if cfg.MaxConcurrentSSDRestores <= 0 {
		cfg.MaxConcurrentSSDRestores = 2
	}
	if cfg.MaxBodyMB <= 0 {
		cfg.MaxBodyMB = 256
	}
	if cfg.HealthInterval <= 0 {
		cfg.HealthInterval = 1 * time.Second
	}
	if cfg.RequestTimeout < 0 {
		cfg.RequestTimeout = 0
	}

	workers := make([]*Worker, len(cfg.Backends))
	for i, b := range cfg.Backends {
		workers[i] = &Worker{
			Index:     i,
			Name:      b.Name,
			BaseURL:   b.URL,
			healthy:   true,
			vramHot:   make(map[string]int),
			ssdParked: NewParkedLRU(cfg.MaxPrefixesPerWorker),
		}
	}

	r := &Router{
		cfg:           cfg,
		startedAt:     time.Now(),
		logger:        logger,
		workers:       workers,
		respOwners:    NewRespOwnerLRU(cfg.MaxResponseOwners),
		routeCounts:   make(map[RouteReason]uint64),
		ssdRestoreSem: make(chan struct{}, cfg.MaxConcurrentSSDRestores),
		healthClient: &http.Client{
			Timeout: 2 * time.Second,
			Transport: &http.Transport{
				MaxIdleConns:        len(workers) * 4,
				MaxIdleConnsPerHost: 4,
				IdleConnTimeout:     60 * time.Second,
				DisableCompression:  true,
			},
		},
		stopCh: make(chan struct{}),
	}

	if cfg.StateFile != "" {
		if err := r.loadStateFile(); err != nil {
			r.logf("warn: could not load state file %q: %v", cfg.StateFile, err)
		}
		r.saveCh = make(chan struct{}, 1)
		r.saveWg.Add(1)
		go r.stateSaverLoop()
	}

	return r, nil
}

func (r *Router) logf(format string, args ...any) {
	if r.logger != nil {
		r.logger.Printf(format, args...)
	}
}

func (r *Router) WorkerCount() int {
	return len(r.workers)
}

func (r *Router) StartHealthLoop() {
	r.healthWg.Add(1)
	go func() {
		defer r.healthWg.Done()
		ticker := time.NewTicker(r.cfg.HealthInterval)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
				r.ProbeAll(ctx)
				cancel()
			case <-r.stopCh:
				return
			}
		}
	}()
}

// Close stops background goroutines and performs one synchronous atomic state flush.
func (r *Router) Close() error {
	var saveErr error
	r.stopOnce.Do(func() {
		close(r.stopCh)
		r.healthWg.Wait()
		r.saveWg.Wait()
		r.healthClient.CloseIdleConnections()
		if r.cfg.StateFile != "" {
			saveErr = r.SaveState()
		}
	})
	return saveErr
}

func (r *Router) touchLocked(w *Worker) {
	w.lastActiveAt = time.Now()
	r.seq++
	w.lastActiveSeq = r.seq
}

func (r *Router) workerByNameLocked(name string) *Worker {
	for _, w := range r.workers {
		if w.Name == name {
			return w
		}
	}
	return nil
}

// Select chooses the best healthy worker for fp and atomically increments its inFlight count.
// Caller must invoke Release or ReleaseReservation when done.
func (r *Router) Select(fp Fingerprint, exclude map[string]bool) (Selection, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	healthy := make([]*Worker, 0, len(r.workers))
	for _, w := range r.workers {
		if !w.healthy {
			continue
		}
		if exclude != nil && exclude[w.Name] {
			continue
		}
		healthy = append(healthy, w)
	}
	if len(healthy) == 0 {
		return Selection{}, ErrNoHealthyWorkers
	}

	reserve := func(w *Worker, reason RouteReason, matched int) Selection {
		w.inFlight++
		r.touchLocked(w)
		return Selection{
			Worker:        w,
			Route:         reason,
			MatchedTokens: matched,
		}
	}

	// Priority 0: Stateful OpenAI Responses previous_response_id hard-pin.
	// Only the owning worker holds the in-memory ResponseStore chain, so never spill
	// to another GPU even if busy or short prompt.
	if fp.PreviousResponseID != "" {
		if entry, ok := r.respOwners.Get(fp.PreviousResponseID); ok {
			owner := r.workerByNameLocked(entry.WorkerName)
			if owner != nil && owner.healthy && (exclude == nil || !exclude[owner.Name]) {
				matched := entry.EstTokens
				if fp.TotalEstTokens > matched {
					matched = fp.TotalEstTokens
				}
				return reserve(owner, RouteRespPin, matched), nil
			}
			return Selection{}, ErrResponseOwnerUnavailable
		}
	}

	if !fp.Empty() {
		// Priority 1: VRAM-Hot hit (scan from longest prefix down to minPrefixIdx).
		for i := len(fp.Prefixes) - 1; i >= 0; i-- {
			hash := fp.Prefixes[i].Hash
			est := fp.Prefixes[i].EstTokens
			var best *Worker
			for _, w := range healthy {
				if _, ok := w.vramHot[hash]; !ok {
					continue
				}
				if best == nil || betterHotCandidate(w, best) {
					best = w
				}
			}
			if best == nil {
				continue
			}
			if best.isIdleLocked() {
				return reserve(best, RouteVRAMHot, est), nil
			}
			idleAlt := r.pickBestIdleLocked(healthy)
			if fp.TotalEstTokens < r.cfg.ShortSpillTokens {
				if idleAlt != nil {
					return reserve(idleAlt, RouteSpillShort, est), nil
				}
				return reserve(r.pickLeastLoadedLocked(healthy), RouteLeastLoaded, 0), nil
			}
			if est >= r.cfg.LongAffinityTokens && best.loadLocked() < r.cfg.MaxAffinityQueue {
				return reserve(best, RouteVRAMHotWait, est), nil
			}
			if idleAlt != nil {
				return reserve(idleAlt, RouteSpillBusy, est), nil
			}
			return reserve(r.pickLeastLoadedLocked(healthy), RouteLeastLoaded, 0), nil
		}

		// Priority 2: SSD-Parked hit (prefer longest match; a >= LongAffinityTokens match
		// beats a tiny idle match if the busy worker is within MaxAffinityQueue).
		var (
			bestIdle       *Worker
			bestIdleIdx    = -1
			bestIdleTokens int
			bestIdleUsed   time.Time

			bestAny       *Worker
			bestAnyIdx    = -1
			bestAnyTokens int
			bestAnyUsed   time.Time
		)
		for i := len(fp.Prefixes) - 1; i >= 0; i-- {
			hash := fp.Prefixes[i].Hash
			est := fp.Prefixes[i].EstTokens
			for _, w := range healthy {
				entry, ok := w.ssdParked.Peek(hash)
				if !ok {
					continue
				}
				matched := est
				if entry.EstTokens > matched {
					matched = entry.EstTokens
				}
				if w.isIdleLocked() {
					if bestIdle == nil ||
						i > bestIdleIdx ||
						(i == bestIdleIdx && (entry.LastUsed.After(bestIdleUsed) ||
							(entry.LastUsed.Equal(bestIdleUsed) && w.Index < bestIdle.Index))) {
						bestIdle = w
						bestIdleIdx = i
						bestIdleTokens = matched
						bestIdleUsed = entry.LastUsed
					}
				}
				if bestAny == nil ||
					i > bestAnyIdx ||
					(i == bestAnyIdx && betterSSDCandidate(w, entry.LastUsed, bestAny, bestAnyUsed)) {
					bestAny = w
					bestAnyIdx = i
					bestAnyTokens = matched
					bestAnyUsed = entry.LastUsed
				}
			}
		}

		if bestIdle != nil {
			// If a busy worker holds a substantially longer (>= LongAffinityTokens) match
			// while the idle match is tiny (< LongAffinityTokens), prefer waiting on bestAny.
			if bestAny != nil && bestAny != bestIdle &&
				bestIdleTokens < r.cfg.LongAffinityTokens &&
				bestAnyTokens >= r.cfg.LongAffinityTokens &&
				bestAnyTokens > bestIdleTokens &&
				fp.TotalEstTokens >= r.cfg.ShortSpillTokens &&
				bestAny.loadLocked() < r.cfg.MaxAffinityQueue {
				return reserve(bestAny, RouteSSDParkedWait, bestAnyTokens), nil
			}
			return reserve(bestIdle, RouteSSDParked, bestIdleTokens), nil
		}
		if bestAny != nil {
			idleAlt := r.pickBestIdleLocked(healthy)
			if fp.TotalEstTokens < r.cfg.ShortSpillTokens {
				if idleAlt != nil {
					return reserve(idleAlt, RouteSpillShort, bestAnyTokens), nil
				}
				return reserve(r.pickLeastLoadedLocked(healthy), RouteLeastLoaded, 0), nil
			}
			if bestAnyTokens >= r.cfg.LongAffinityTokens && bestAny.loadLocked() < r.cfg.MaxAffinityQueue {
				return reserve(bestAny, RouteSSDParkedWait, bestAnyTokens), nil
			}
			if idleAlt != nil {
				return reserve(idleAlt, RouteSpillBusy, bestAnyTokens), nil
			}
			return reserve(r.pickLeastLoadedLocked(healthy), RouteLeastLoaded, 0), nil
		}
	}

	// Priority 3: New session / no match -> idle worker with LRU eviction protection.
	if idle := r.pickBestIdleLocked(healthy); idle != nil {
		return reserve(idle, RouteIdleLRU, 0), nil
	}

	// Priority 4: All workers busy -> least loaded, tie-break oldest lastActiveSeq (LRU).
	return reserve(r.pickLeastLoadedLocked(healthy), RouteLeastLoaded, 0), nil
}

func (r *Router) pickLeastLoadedLocked(healthy []*Worker) *Worker {
	best := healthy[0]
	for _, w := range healthy[1:] {
		if betterLeastLoaded(w, best) {
			best = w
		}
	}
	return best
}

func betterHotCandidate(a, b *Worker) bool {
	aIdle := a.isIdleLocked()
	bIdle := b.isIdleLocked()
	if aIdle != bIdle {
		return aIdle
	}
	aLoad := a.loadLocked()
	bLoad := b.loadLocked()
	if aLoad != bLoad {
		return aLoad < bLoad
	}
	if a.lastActiveSeq != b.lastActiveSeq {
		return a.lastActiveSeq > b.lastActiveSeq
	}
	return a.Index < b.Index
}

func betterSSDCandidate(a *Worker, aUsed time.Time, b *Worker, bUsed time.Time) bool {
	aIdle := a.isIdleLocked()
	bIdle := b.isIdleLocked()
	if aIdle != bIdle {
		return aIdle
	}
	aLoad := a.loadLocked()
	bLoad := b.loadLocked()
	if aLoad != bLoad {
		return aLoad < bLoad
	}
	if !aUsed.Equal(bUsed) {
		return aUsed.After(bUsed)
	}
	return a.Index < b.Index
}

func betterLeastLoaded(a, b *Worker) bool {
	aLoad := a.loadLocked()
	bLoad := b.loadLocked()
	if aLoad != bLoad {
		return aLoad < bLoad
	}
	if a.lastActiveSeq != b.lastActiveSeq {
		return a.lastActiveSeq < b.lastActiveSeq
	}
	return a.Index < b.Index
}

// pickBestIdleLocked selects an idle worker, preferring one with no live vramHot
// session first and otherwise choosing the oldest lastActiveSeq (LRU).
func (r *Router) pickBestIdleLocked(healthy []*Worker) *Worker {
	var best *Worker
	for _, w := range healthy {
		if !w.isIdleLocked() {
			continue
		}
		if best == nil {
			best = w
			continue
		}
		wEmpty := len(w.vramHot) == 0
		bEmpty := len(best.vramHot) == 0
		if wEmpty != bEmpty {
			if wEmpty {
				best = w
			}
			continue
		}
		if w.lastActiveSeq != best.lastActiveSeq {
			if w.lastActiveSeq < best.lastActiveSeq {
				best = w
			}
			continue
		}
		if w.Index < best.Index {
			best = w
		}
	}
	return best
}

func (r *Router) makeSSDRestoreReleaser() func() {
	r.ssdRestoresActive.Add(1)
	r.mu.Lock()
	r.ssdRestoresTotal++
	r.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			r.ssdRestoresActive.Add(-1)
			<-r.ssdRestoreSem
		})
	}
}

// TryAcquireSSDRestore attempts a non-blocking acquire of an SSD restore slot.
func (r *Router) TryAcquireSSDRestore() (func(), bool) {
	select {
	case r.ssdRestoreSem <- struct{}{}:
		return r.makeSSDRestoreReleaser(), true
	default:
		return nil, false
	}
}

// AcquireSSDRestore acquires a concurrency slot for large (>=64K est token)
// idle SSD-parked restores, respecting ctx cancellation.
func (r *Router) AcquireSSDRestore(ctx context.Context) (func(), error) {
	select {
	case r.ssdRestoreSem <- struct{}{}:
		return r.makeSSDRestoreReleaser(), nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// demoteVRAMHotLocked moves a bounded checkpoint subset of w.vramHot into w.ssdParked
// (if maxEstTokens >= 1024) and clears w.vramHot. Caller must hold r.mu.
func (r *Router) demoteVRAMHotLocked(w *Worker, now time.Time) bool {
	if len(w.vramHot) == 0 && w.vramHotRoot == "" {
		return false
	}
	ckpts := selectDemoteCheckpoints(w.vramHot, w.vramHotRoot)
	for _, item := range ckpts {
		w.ssdParked.Put(item.hash, item.tok, now)
	}
	w.vramHot = make(map[string]int)
	w.vramHotRoot = ""
	if len(ckpts) > 0 {
		r.triggerAsyncSaveLocked()
		return true
	}
	return false
}

// CommitSession promotes fp's prefix hashes to vramHot on w, demoting any
// previous distinct session (with maxEstTokens >= 1024, compacted to <=17
// checkpoints) into w.ssdParked.
func (r *Router) CommitSession(w *Worker, fp Fingerprint) {
	if fp.Empty() {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.commitSessionLocked(w, fp)
}

func (r *Router) commitSessionLocked(w *Worker, fp Fingerprint) {
	newRoot := fp.RootHash()
	now := time.Now()
	stateDirty := false

	if w.vramHotRoot != "" && w.vramHotRoot != newRoot {
		if r.demoteVRAMHotLocked(w, now) {
			stateDirty = true
		}
	}

	w.vramHotRoot = newRoot
	if w.vramHot == nil {
		w.vramHot = make(map[string]int, len(fp.Prefixes))
	}
	for _, p := range fp.Prefixes {
		if prev, ok := w.vramHot[p.Hash]; !ok || p.EstTokens > prev {
			w.vramHot[p.Hash] = p.EstTokens
		}
		if _, inSSD := w.ssdParked.Peek(p.Hash); inSSD {
			w.ssdParked.Delete(p.Hash)
			stateDirty = true
		}
	}
	if fp.TotalEstTokens >= minParkDemoteTokens {
		stateDirty = true
	}
	r.touchLocked(w)
	if stateDirty {
		r.triggerAsyncSaveLocked()
	}
}

// CommitPinnedResponse updates VRAM-hot bookkeeping after a chained
// previous_response_id turn completes on its pinned worker without demoting the
// chain's existing vramHotRoot (since delta turns only carry new input items).
func (r *Router) CommitPinnedResponse(w *Worker, prevRespID string, fp Fingerprint) {
	r.mu.Lock()
	defer r.mu.Unlock()

	parent, hasParent := r.respOwners.Peek(prevRespID)
	if hasParent && parent.RootHash != "" {
		if w.vramHotRoot == parent.RootHash {
			if fp.TotalEstTokens > 0 {
				if prev := w.vramHot[parent.RootHash]; parent.EstTokens+fp.TotalEstTokens > prev {
					w.vramHot[parent.RootHash] = parent.EstTokens + fp.TotalEstTokens
				}
			}
			r.touchLocked(w)
			return
		}
		now := time.Now()
		stateDirty := false
		if w.vramHotRoot != "" {
			if r.demoteVRAMHotLocked(w, now) {
				stateDirty = true
			}
		}
		w.vramHotRoot = parent.RootHash
		if w.vramHot == nil {
			w.vramHot = make(map[string]int)
		}
		est := parent.EstTokens + fp.TotalEstTokens
		if est <= 0 {
			est = parent.EstTokens
		}
		w.vramHot[parent.RootHash] = est
		if _, inSSD := w.ssdParked.Peek(parent.RootHash); inSSD {
			w.ssdParked.Delete(parent.RootHash)
			stateDirty = true
		}
		r.touchLocked(w)
		if stateDirty {
			r.triggerAsyncSaveLocked()
		}
		return
	}
	r.touchLocked(w)
}

// LookupResponseOwner returns the owning worker metadata and current health for respID.
func (r *Router) LookupResponseOwner(respID string) (RespOwnerEntry, *Worker, bool, bool) {
	if respID == "" {
		return RespOwnerEntry{}, nil, false, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	entry, ok := r.respOwners.Peek(respID)
	if !ok {
		return RespOwnerEntry{}, nil, false, false
	}
	wk := r.workerByNameLocked(entry.WorkerName)
	if wk == nil {
		return RespOwnerEntry{}, nil, false, false
	}
	return entry, wk, wk.healthy, true
}

// RegisterResponseOwner records that workerName owns respID. For chained turns
// (prevRespID != ""), it inherits the parent's rootHash and accumulates estTokens.
func (r *Router) RegisterResponseOwner(respID, workerName, prevRespID, rootHash string, deltaEstTokens, actualPromptTokens int) {
	if respID == "" || workerName == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	estTokens := deltaEstTokens
	if prevRespID != "" {
		if parent, ok := r.respOwners.Peek(prevRespID); ok && parent.WorkerName == workerName {
			if parent.RootHash != "" {
				rootHash = parent.RootHash
			}
			estTokens = parent.EstTokens + deltaEstTokens
		}
	}
	if actualPromptTokens > estTokens {
		estTokens = actualPromptTokens
	}
	r.respOwners.Put(RespOwnerEntry{
		RespID:     respID,
		WorkerName: workerName,
		RootHash:   rootHash,
		EstTokens:  estTokens,
		UpdatedAt:  time.Now(),
	})
}

// DeleteResponseOwner removes respID from the response ownership LRU.
func (r *Router) DeleteResponseOwner(respID string) {
	if respID == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.respOwners.Delete(respID)
}

// Release finishes an active request on w, clearing stale remoteRunning/remoteWaiting
// and bumping releaseSeq when w.inFlight reaches 0 so an in-flight /health poll cannot
// mark an idle worker spuriously busy.
func (r *Router) Release(w *Worker) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if w.inFlight > 0 {
		w.inFlight--
	}
	if w.inFlight == 0 {
		w.releaseSeq++
		w.remoteRunning = false
		w.remoteWaiting = 0
	}
	r.touchLocked(w)
}

// ReleaseReservation undoes a Select() reservation that never dispatched to the backend
// (e.g. while stepping aside to wait on ssdRestoreSem) without altering LRU ordering.
func (r *Router) ReleaseReservation(w *Worker) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if w.inFlight > 0 {
		w.inFlight--
	}
}

func (r *Router) MarkUnhealthy(w *Worker, reason string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	w.healthy = false
	w.remoteRunning = false
	w.remoteWaiting = 0
	w.lastHealthErr = reason
}

func (r *Router) RecordRoute(reason RouteReason) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.totalRequests++
	r.routeCounts[reason]++
}

func (r *Router) RecordUsage(promptTokens, cachedTokens, completionTokens int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if promptTokens > 0 {
		r.promptTokensTotal += uint64(promptTokens)
	}
	if cachedTokens > 0 {
		r.cachedTokensTotal += uint64(cachedTokens)
	}
	if completionTokens > 0 {
		r.completionTokensTotal += uint64(completionTokens)
	}
}

func (r *Router) RecordClientCancel() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.clientCancels++
}

func (r *Router) FirstHealthyWorker() *Worker {
	return r.FirstHealthyWorkerExcluding(nil)
}

func (r *Router) FirstHealthyWorkerExcluding(exclude map[string]bool) *Worker {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, w := range r.workers {
		if !w.healthy {
			continue
		}
		if exclude != nil && exclude[w.Name] {
			continue
		}
		return w
	}
	return nil
}

func (r *Router) HealthyWorkers() []*Worker {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]*Worker, 0, len(r.workers))
	for _, w := range r.workers {
		if w.healthy {
			out = append(out, w)
		}
	}
	return out
}

type backendHealthResponse struct {
	Status   string          `json:"status"`
	Model    string          `json:"model"`
	Running  json.RawMessage `json:"running"`
	Waiting  int             `json:"waiting"`
	MaxQueue int             `json:"max_queue"`
}

func parseFlexibleRunning(raw json.RawMessage) bool {
	if len(raw) == 0 {
		return false
	}
	var b bool
	if err := json.Unmarshal(raw, &b); err == nil {
		return b
	}
	var n int
	if err := json.Unmarshal(raw, &n); err == nil {
		return n > 0
	}
	return false
}

// ProbeAll concurrently queries /health on every configured backend.
func (r *Router) ProbeAll(ctx context.Context) {
	var wg sync.WaitGroup
	for _, w := range r.workers {
		wg.Add(1)
		go func(worker *Worker) {
			defer wg.Done()
			r.probeWorker(ctx, worker)
		}(w)
	}
	wg.Wait()
}

func (r *Router) probeWorker(ctx context.Context, w *Worker) {
	r.mu.Lock()
	snapSeq := w.releaseSeq
	r.mu.Unlock()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, w.BaseURL+"/health", nil)
	if err != nil {
		r.MarkUnhealthy(w, err.Error())
		return
	}
	resp, err := r.healthClient.Do(req)
	if err != nil {
		r.MarkUnhealthy(w, err.Error())
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		r.MarkUnhealthy(w, fmt.Sprintf("health status %d", resp.StatusCode))
		return
	}

	var hr backendHealthResponse
	if err := json.NewDecoder(resp.Body).Decode(&hr); err != nil {
		r.MarkUnhealthy(w, fmt.Sprintf("invalid health json: %v", err))
		return
	}
	if hr.Status != "" && hr.Status != "ok" {
		r.MarkUnhealthy(w, fmt.Sprintf("health status=%s", hr.Status))
		return
	}

	running := parseFlexibleRunning(hr.Running)

	r.mu.Lock()
	wasHealthy := w.healthy
	w.healthy = true
	w.lastHealthErr = ""
	if hr.Model != "" {
		w.remoteModel = hr.Model
	}
	if !wasHealthy {
		// Worker recovered from unhealthy -> healthy; assume VRAM and in-memory
		// ResponseStore were lost on restart, demote VRAM to ssdParked and purge respOwners.
		r.demoteVRAMHotLocked(w, time.Now())
		r.respOwners.DeleteByWorker(w.Name)
	}
	// Ignore stale running/waiting from a probe started before a local release-to-idle.
	if w.releaseSeq == snapSeq || w.inFlight > 0 {
		w.remoteRunning = running
		w.remoteWaiting = hr.Waiting
	}
	w.remoteMaxQueue = hr.MaxQueue
	r.mu.Unlock()
}

type WorkerHealthView struct {
	Name              string `json:"name"`
	URL               string `json:"url"`
	Healthy           bool   `json:"healthy"`
	Model             string `json:"model,omitempty"`
	Running           bool   `json:"running"`
	Waiting           int    `json:"waiting"`
	MaxQueue          int    `json:"max_queue"`
	InFlight          int    `json:"in_flight"`
	VRAMHotPrefixes   int    `json:"vram_hot_prefixes"`
	SSDParkedPrefixes int    `json:"ssd_parked_prefixes"`
	LastError         string `json:"last_error,omitempty"`
}

type AggregatedHealth struct {
	Status         string             `json:"status"`
	Model          string             `json:"model"`
	Running        bool               `json:"running"`
	Waiting        int                `json:"waiting"`
	MaxQueue       int                `json:"max_queue"`
	HealthyWorkers int                `json:"healthy_workers"`
	TotalWorkers   int                `json:"total_workers"`
	Workers        []WorkerHealthView `json:"workers"`
}

func (r *Router) HealthSnapshot() AggregatedHealth {
	r.mu.Lock()
	defer r.mu.Unlock()

	out := AggregatedHealth{
		Status:       "unhealthy",
		TotalWorkers: len(r.workers),
		Workers:      make([]WorkerHealthView, len(r.workers)),
	}

	for i, w := range r.workers {
		running := false
		waiting := 0
		if w.healthy {
			running = w.remoteRunning || w.inFlight > 0
			waiting = w.remoteWaiting
		}
		out.Workers[i] = WorkerHealthView{
			Name:              w.Name,
			URL:               w.BaseURL,
			Healthy:           w.healthy,
			Model:             w.remoteModel,
			Running:           running,
			Waiting:           waiting,
			MaxQueue:          w.remoteMaxQueue,
			InFlight:          w.inFlight,
			VRAMHotPrefixes:   len(w.vramHot),
			SSDParkedPrefixes: w.ssdParked.Len(),
			LastError:         w.lastHealthErr,
		}
		if w.healthy {
			out.HealthyWorkers++
			if out.Model == "" && w.remoteModel != "" {
				out.Model = w.remoteModel
			}
			if running {
				out.Running = true
			}
			out.Waiting += waiting
			out.MaxQueue += w.remoteMaxQueue
		}
	}
	if out.HealthyWorkers > 0 {
		out.Status = "ok"
	}
	return out
}

type RouterTelemetry struct {
	UptimeS           float64                         `json:"uptime_s"`
	HealthyWorkers    int                             `json:"healthy_workers"`
	TotalWorkers      int                             `json:"total_workers"`
	TotalRequests     uint64                          `json:"total_requests"`
	Routes            map[RouteReason]uint64          `json:"routes"`
	VRAMHitRate       float64                         `json:"vram_hit_rate"`
	SSDHitRate        float64                         `json:"ssd_hit_rate"`
	PrefixHitRate     float64                         `json:"prefix_hit_rate"`
	PromptTokensTotal uint64                          `json:"prompt_tokens_total"`
	CachedTokensTotal uint64                          `json:"cached_tokens_total"`
	CompletionTokens  uint64                          `json:"completion_tokens_total"`
	TokenCacheHitRate float64                         `json:"token_cache_hit_rate"`
	SSDRestoresTotal  uint64                          `json:"ssd_restores_total"`
	SSDRestoresActive int64                           `json:"ssd_restores_active"`
	ClientCancels     uint64                          `json:"client_cancels"`
	ActiveSessions    int                             `json:"active_sessions"`
	ResponseOwners    int                             `json:"response_owners"`
	Workers           map[string]WorkerTelemetryEntry `json:"workers"`
}

type WorkerTelemetryEntry struct {
	Healthy           bool `json:"healthy"`
	InFlight          int  `json:"in_flight"`
	RemoteRunning     bool `json:"remote_running"`
	RemoteWaiting     int  `json:"remote_waiting"`
	VRAMHotPrefixes   int  `json:"vram_hot_prefixes"`
	SSDParkedPrefixes int  `json:"ssd_parked_prefixes"`
}

func (r *Router) TelemetrySnapshot() RouterTelemetry {
	r.mu.Lock()
	defer r.mu.Unlock()

	routes := map[RouteReason]uint64{
		RouteVRAMHot:       r.routeCounts[RouteVRAMHot],
		RouteVRAMHotWait:   r.routeCounts[RouteVRAMHotWait],
		RouteSSDParked:     r.routeCounts[RouteSSDParked],
		RouteSSDParkedWait: r.routeCounts[RouteSSDParkedWait],
		RouteSpillShort:    r.routeCounts[RouteSpillShort],
		RouteSpillBusy:     r.routeCounts[RouteSpillBusy],
		RouteIdleLRU:       r.routeCounts[RouteIdleLRU],
		RouteLeastLoaded:   r.routeCounts[RouteLeastLoaded],
		RouteFailover:      r.routeCounts[RouteFailover],
		RouteRespPin:       r.routeCounts[RouteRespPin],
	}

	vramHits := routes[RouteVRAMHot] + routes[RouteVRAMHotWait]
	ssdHits := routes[RouteSSDParked] + routes[RouteSSDParkedWait]

	var vramRate, ssdRate, prefixRate, tokCacheRate float64
	if r.totalRequests > 0 {
		total := float64(r.totalRequests)
		vramRate = float64(vramHits) / total
		ssdRate = float64(ssdHits) / total
		prefixRate = float64(vramHits+ssdHits+routes[RouteRespPin]) / total
	}
	if r.promptTokensTotal > 0 {
		tokCacheRate = float64(r.cachedTokensTotal) / float64(r.promptTokensTotal)
	}

	healthyCount := 0
	activeSessions := 0
	workerViews := make(map[string]WorkerTelemetryEntry, len(r.workers))
	for _, w := range r.workers {
		if w.healthy {
			healthyCount++
		}
		if len(w.vramHot) > 0 {
			activeSessions++
		}
		workerViews[w.Name] = WorkerTelemetryEntry{
			Healthy:           w.healthy,
			InFlight:          w.inFlight,
			RemoteRunning:     w.remoteRunning,
			RemoteWaiting:     w.remoteWaiting,
			VRAMHotPrefixes:   len(w.vramHot),
			SSDParkedPrefixes: w.ssdParked.Len(),
		}
	}

	return RouterTelemetry{
		UptimeS:           time.Since(r.startedAt).Seconds(),
		HealthyWorkers:    healthyCount,
		TotalWorkers:      len(r.workers),
		TotalRequests:     r.totalRequests,
		Routes:            routes,
		VRAMHitRate:       vramRate,
		SSDHitRate:        ssdRate,
		PrefixHitRate:     prefixRate,
		PromptTokensTotal: r.promptTokensTotal,
		CachedTokensTotal: r.cachedTokensTotal,
		CompletionTokens:  r.completionTokensTotal,
		TokenCacheHitRate: tokCacheRate,
		SSDRestoresTotal:  r.ssdRestoresTotal,
		SSDRestoresActive: r.ssdRestoresActive.Load(),
		ClientCancels:     r.clientCancels,
		ActiveSessions:    activeSessions,
		ResponseOwners:    r.respOwners.Len(),
		Workers:           workerViews,
	}
}
