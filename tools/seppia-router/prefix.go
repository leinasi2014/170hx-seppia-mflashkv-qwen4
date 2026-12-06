package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"io"
	"sort"
	"strings"
)

const (
	prefixHashDomain     = "seppia-prefix-v1"
	estTokensPerImage    = 2000
	estBytesPerTextToken = 4
)

type PrefixEntry struct {
	Hash      string
	EstTokens int
	MsgIdx    int
}

type Fingerprint struct {
	Prefixes       []PrefixEntry
	TotalEstTokens int
	MinPrefixIdx   int
	PromptCacheKey string
}

func (f Fingerprint) Empty() bool {
	return len(f.Prefixes) == 0
}

func (f Fingerprint) RootHash() string {
	if len(f.Prefixes) == 0 {
		return ""
	}
	return f.Prefixes[0].Hash
}

// FingerprintRequest extracts rolling SHA-256 prefix keys and cumulative token
// estimates from a /v1/chat/completions JSON body using a zero-copy byte scanner
// directly over rawBody (zero duplication of large base64 images).
// Shared system/developer-only prefixes (idx < minPrefixIdx) are never emitted
// as standalone keys to prevent cross-session collisions.
func FingerprintRequest(rawBody []byte, sessionIDHeader string) Fingerprint {
	var fp Fingerprint
	trimmed := bytes.TrimSpace(rawBody)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	var (
		messagesRaw   []byte
		toolsRaw      []byte
		toolChoiceRaw []byte
		pckRaw        []byte
	)

	sc := jsonScanner{data: trimmed}
	if !sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "messages":
			messagesRaw = val
		case "tools":
			toolsRaw = val
		case "tool_choice":
			toolChoiceRaw = val
		case "prompt_cache_key":
			pckRaw = val
		}
		return true
	}) {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	fp.PromptCacheKey = decodeJSONStringSlice(pckRaw)

	if len(messagesRaw) == 0 || messagesRaw[0] != '[' {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	type msgSpan struct {
		raw  []byte
		role string
	}
	var msgs []msgSpan
	minPrefixIdx := -1

	msgArr := jsonScanner{data: messagesRaw}
	if !msgArr.scanArray(func(elem []byte) bool {
		role := extractMessageRole(elem)
		idx := len(msgs)
		msgs = append(msgs, msgSpan{raw: elem, role: role})
		if minPrefixIdx < 0 && role != "system" && role != "developer" {
			minPrefixIdx = idx
		}
		return true
	}) {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}

	if len(msgs) == 0 {
		fp.TotalEstTokens = len(rawBody) / estBytesPerTextToken
		return fp
	}
	if minPrefixIdx < 0 {
		minPrefixIdx = len(msgs) - 1
	}
	fp.MinPrefixIdx = minPrefixIdx

	h := sha256.New()
	writeTaggedString(h, "dom", prefixHashDomain)

	sid := strings.TrimSpace(sessionIDHeader)
	if fp.PromptCacheKey != "" {
		writeTaggedString(h, "pck", fp.PromptCacheKey)
	}
	if sid != "" {
		writeTaggedString(h, "sid", sid)
	}

	var cumTextBytes int64
	var cumImages int

	if !isEmptyJSONListOrNull(toolsRaw) {
		n := writeTaggedCanonicalJSON(h, "tools", toolsRaw)
		cumTextBytes += int64(n)
	}
	if !isNullOrEmpty(toolChoiceRaw) {
		n := writeTaggedCanonicalJSON(h, "tc", toolChoiceRaw)
		cumTextBytes += int64(n)
	}

	for i := 0; i < minPrefixIdx; i++ {
		tb, imgs := hashMessageRaw(h, msgs[i].raw)
		cumTextBytes += tb
		cumImages += imgs
	}

	fp.Prefixes = make([]PrefixEntry, 0, len(msgs)-minPrefixIdx)
	var sumBuf [sha256.Size]byte
	for i := minPrefixIdx; i < len(msgs); i++ {
		tb, imgs := hashMessageRaw(h, msgs[i].raw)
		cumTextBytes += tb
		cumImages += imgs

		sum := h.Sum(sumBuf[:0])
		est := int(cumTextBytes/estBytesPerTextToken) + cumImages*estTokensPerImage
		fp.Prefixes = append(fp.Prefixes, PrefixEntry{
			Hash:      hex.EncodeToString(sum),
			EstTokens: est,
			MsgIdx:    i,
		})
	}

	fp.TotalEstTokens = int(cumTextBytes/estBytesPerTextToken) + cumImages*estTokensPerImage
	return fp
}

func extractMessageRole(rawMsg []byte) string {
	if len(rawMsg) == 0 || rawMsg[0] != '{' {
		return ""
	}
	var role string
	sc := jsonScanner{data: rawMsg}
	sc.scanObject(func(key, val []byte) bool {
		if len(key) == 4 && string(key) == "role" {
			role = strings.ToLower(strings.TrimSpace(decodeJSONStringSlice(val)))
			return false
		}
		return true
	})
	return role
}

func hashMessageRaw(h io.Writer, rawMsg []byte) (int64, int) {
	if len(rawMsg) == 0 || rawMsg[0] != '{' {
		n := writeTaggedCanonicalJSON(h, "mraw", rawMsg)
		return int64(n), 0
	}

	var (
		roleRaw       []byte
		nameRaw       []byte
		toolCallIDRaw []byte
		contentRaw    []byte
		toolCallsRaw  []byte
	)
	sc := jsonScanner{data: rawMsg}
	if !sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "role":
			roleRaw = val
		case "name":
			nameRaw = val
		case "tool_call_id":
			toolCallIDRaw = val
		case "content":
			contentRaw = val
		case "tool_calls":
			toolCallsRaw = val
		}
		return true
	}) {
		n := writeTaggedCanonicalJSON(h, "mraw", rawMsg)
		return int64(n), 0
	}

	var textBytes int64
	var images int

	role := strings.ToLower(strings.TrimSpace(decodeJSONStringSlice(roleRaw)))
	writeTaggedString(h, "role", role)
	textBytes += int64(len(role))

	if name := decodeJSONStringSlice(nameRaw); name != "" {
		writeTaggedString(h, "name", name)
		textBytes += int64(len(name))
	}
	if tcid := decodeJSONStringSlice(toolCallIDRaw); tcid != "" {
		writeTaggedString(h, "tcid", tcid)
		textBytes += int64(len(tcid))
	}

	content := bytes.TrimSpace(contentRaw)
	switch {
	case len(content) == 0 || bytes.Equal(content, []byte("null")):
		writeTaggedBytes(h, "cnull", nil)
	case content[0] == '"':
		textBytes += hashJSONStringSlice(h, "cstr", content)
	case content[0] == '[':
		// Count parts first? Stream with start/end delimiters to avoid slice allocation.
		writeTaggedString(h, "carr", "start")
		arrSc := jsonScanner{data: content}
		if arrSc.scanArray(func(elem []byte) bool {
			tb, imgs := hashContentPartRaw(h, elem)
			textBytes += tb
			images += imgs
			return true
		}) {
			writeTaggedString(h, "carr", "end")
		} else {
			writeTaggedBytes(h, "craw", content)
			textBytes += int64(len(content))
		}
	default:
		n := writeTaggedCanonicalJSON(h, "cjson", content)
		textBytes += int64(n)
	}

	if !isEmptyJSONListOrNull(toolCallsRaw) {
		n := writeTaggedCanonicalJSON(h, "tcalls", toolCallsRaw)
		textBytes += int64(n)
	}

	if role == "" && len(content) == 0 && len(nameRaw) == 0 && len(toolCallIDRaw) == 0 && len(toolCallsRaw) == 0 {
		n := writeTaggedCanonicalJSON(h, "mraw", rawMsg)
		textBytes += int64(n)
	}

	return textBytes, images
}

func hashContentPartRaw(h io.Writer, rawPart []byte) (int64, int) {
	trimmed := bytes.TrimSpace(rawPart)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		n := writeTaggedCanonicalJSON(h, "part", trimmed)
		return int64(n), 0
	}

	var (
		typeRaw     []byte
		textRaw     []byte
		imageURLRaw []byte
		imageRaw    []byte
		urlRaw      []byte
		sourceRaw   []byte
	)
	sc := jsonScanner{data: trimmed}
	if !sc.scanObject(func(key, val []byte) bool {
		switch string(key) {
		case "type":
			typeRaw = val
		case "text":
			textRaw = val
		case "image_url":
			imageURLRaw = val
		case "image":
			imageRaw = val
		case "url":
			urlRaw = val
		case "source":
			sourceRaw = val
		}
		return true
	}) {
		n := writeTaggedCanonicalJSON(h, "part", trimmed)
		return int64(n), 0
	}

	ptype := decodeJSONStringSlice(typeRaw)
	switch ptype {
	case "text", "input_text":
		writeTaggedString(h, "ptype", ptype)
		tb := hashJSONStringSlice(h, "ptext", bytes.TrimSpace(textRaw))
		return tb, 0
	case "image_url", "input_image", "image":
		writeTaggedString(h, "pimg", ptype)
		hashImageFieldsRaw(h, imageURLRaw, imageRaw, urlRaw, sourceRaw)
		return 0, 1
	default:
		n := writeTaggedCanonicalJSON(h, "part", trimmed)
		return int64(n), 0
	}
}

// hashImageFieldsRaw hashes image URL or base64 slices directly from rawBody
// with zero heap copies and zero base64 decoding.
func hashImageFieldsRaw(h io.Writer, imageURLRaw, imageRaw, urlRaw, sourceRaw []byte) {
	if raw := bytes.TrimSpace(imageURLRaw); len(raw) > 0 && !bytes.Equal(raw, []byte("null")) {
		if raw[0] == '{' {
			var uRaw, detRaw []byte
			sc := jsonScanner{data: raw}
			if sc.scanObject(func(key, val []byte) bool {
				switch string(key) {
				case "url":
					uRaw = val
				case "detail":
					detRaw = val
				}
				return true
			}) {
				writeTaggedBytes(h, "iurl", bytes.TrimSpace(uRaw))
				if det := decodeJSONStringSlice(detRaw); det != "" {
					writeTaggedString(h, "idet", det)
				}
				return
			}
		}
		writeTaggedBytes(h, "iurl", raw)
		return
	}
	if raw := bytes.TrimSpace(imageRaw); len(raw) > 0 && !bytes.Equal(raw, []byte("null")) {
		writeTaggedBytes(h, "iimg", raw)
		return
	}
	if raw := bytes.TrimSpace(urlRaw); len(raw) > 0 && !bytes.Equal(raw, []byte("null")) {
		writeTaggedBytes(h, "iurl2", raw)
		return
	}
	if raw := bytes.TrimSpace(sourceRaw); len(raw) > 0 && !bytes.Equal(raw, []byte("null")) {
		if raw[0] == '{' {
			var sTypeRaw, sMimeRaw, sDataRaw, sURLRaw []byte
			sc := jsonScanner{data: raw}
			if sc.scanObject(func(key, val []byte) bool {
				switch string(key) {
				case "type":
					sTypeRaw = val
				case "media_type":
					sMimeRaw = val
				case "data":
					sDataRaw = val
				case "url":
					sURLRaw = val
				}
				return true
			}) {
				writeTaggedString(h, "stype", decodeJSONStringSlice(sTypeRaw))
				if mime := decodeJSONStringSlice(sMimeRaw); mime != "" {
					writeTaggedString(h, "smime", mime)
				}
				if d := bytes.TrimSpace(sDataRaw); len(d) > 0 {
					writeTaggedBytes(h, "sdata", d)
				}
				if u := bytes.TrimSpace(sURLRaw); len(u) > 0 {
					writeTaggedBytes(h, "surl", u)
				}
				return
			}
		}
		writeTaggedBytes(h, "isrc", raw)
	}
}

// hashJSONStringSlice hashes a JSON string literal directly from raw bytes when
// unescaped (zero alloc), falling back to json.Unmarshal when escapes exist.
func hashJSONStringSlice(h io.Writer, tag string, raw []byte) int64 {
	if len(raw) >= 2 && raw[0] == '"' && raw[len(raw)-1] == '"' {
		inner := raw[1 : len(raw)-1]
		if bytes.IndexByte(inner, '\\') < 0 {
			writeTaggedBytes(h, tag, inner)
			return int64(len(inner))
		}
		var s string
		if err := json.Unmarshal(raw, &s); err == nil {
			writeTaggedString(h, tag, s)
			return int64(len(s))
		}
	}
	writeTaggedBytes(h, tag, raw)
	return int64(len(raw))
}

func decodeJSONStringSlice(raw []byte) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) < 2 || trimmed[0] != '"' || trimmed[len(trimmed)-1] != '"' {
		return ""
	}
	inner := trimmed[1 : len(trimmed)-1]
	if bytes.IndexByte(inner, '\\') < 0 {
		return string(inner)
	}
	var s string
	if err := json.Unmarshal(trimmed, &s); err != nil {
		return ""
	}
	return s
}

func isNullOrEmpty(raw []byte) bool {
	t := bytes.TrimSpace(raw)
	return len(t) == 0 || bytes.Equal(t, []byte("null"))
}

func isNonNullJSON(raw []byte) bool {
	return !isNullOrEmpty(raw)
}

func isEmptyJSONListOrNull(raw []byte) bool {
	t := bytes.TrimSpace(raw)
	if len(t) == 0 || bytes.Equal(t, []byte("null")) {
		return true
	}
	if len(t) >= 2 && t[0] == '[' && t[len(t)-1] == ']' {
		return len(bytes.TrimSpace(t[1:len(t)-1])) == 0
	}
	return false
}

// jsonScanner walks RFC 8259 JSON in-place over data returning zero-copy subslices.
type jsonScanner struct {
	data []byte
	pos  int
}

func (s *jsonScanner) skipWS() {
	for s.pos < len(s.data) {
		switch s.data[s.pos] {
		case ' ', '\t', '\r', '\n':
			s.pos++
		default:
			return
		}
	}
}

// scanObject parses a JSON object starting at s.pos and invokes fn(unescapedOrRawKey, rawValSlice)
// for each member. If fn returns false, scanning stops early and returns true.
func (s *jsonScanner) scanObject(fn func(key, val []byte) bool) bool {
	s.skipWS()
	if s.pos >= len(s.data) || s.data[s.pos] != '{' {
		return false
	}
	s.pos++
	s.skipWS()
	if s.pos < len(s.data) && s.data[s.pos] == '}' {
		s.pos++
		return true
	}
	for {
		s.skipWS()
		keyRaw, ok := s.readStringSlice()
		if !ok {
			return false
		}
		key := unquoteKey(keyRaw)
		s.skipWS()
		if s.pos >= len(s.data) || s.data[s.pos] != ':' {
			return false
		}
		s.pos++
		s.skipWS()
		valStart := s.pos
		if !s.skipValue() {
			return false
		}
		valSlice := s.data[valStart:s.pos]
		if !fn(key, valSlice) {
			return true
		}
		s.skipWS()
		if s.pos >= len(s.data) {
			return false
		}
		switch s.data[s.pos] {
		case ',':
			s.pos++
		case '}':
			s.pos++
			return true
		default:
			return false
		}
	}
}

func (s *jsonScanner) scanArray(fn func(elem []byte) bool) bool {
	s.skipWS()
	if s.pos >= len(s.data) || s.data[s.pos] != '[' {
		return false
	}
	s.pos++
	s.skipWS()
	if s.pos < len(s.data) && s.data[s.pos] == ']' {
		s.pos++
		return true
	}
	for {
		s.skipWS()
		elemStart := s.pos
		if !s.skipValue() {
			return false
		}
		if !fn(s.data[elemStart:s.pos]) {
			return true
		}
		s.skipWS()
		if s.pos >= len(s.data) {
			return false
		}
		switch s.data[s.pos] {
		case ',':
			s.pos++
		case ']':
			s.pos++
			return true
		default:
			return false
		}
	}
}

func (s *jsonScanner) readStringSlice() ([]byte, bool) {
	if s.pos >= len(s.data) || s.data[s.pos] != '"' {
		return nil, false
	}
	start := s.pos
	s.pos++
	for s.pos < len(s.data) {
		b := s.data[s.pos]
		if b == '"' {
			s.pos++
			return s.data[start:s.pos], true
		}
		if b == '\\' {
			s.pos += 2
			continue
		}
		s.pos++
	}
	return nil, false
}

func (s *jsonScanner) skipValue() bool {
	s.skipWS()
	if s.pos >= len(s.data) {
		return false
	}
	switch s.data[s.pos] {
	case '"':
		_, ok := s.readStringSlice()
		return ok
	case '{', '[':
		depth := 0
		for s.pos < len(s.data) {
			switch s.data[s.pos] {
			case '"':
				if _, ok := s.readStringSlice(); !ok {
					return false
				}
				continue
			case '{', '[':
				depth++
			case '}', ']':
				depth--
				if depth == 0 {
					s.pos++
					return true
				}
			}
			s.pos++
		}
		return false
	case 't':
		if s.pos+4 <= len(s.data) && string(s.data[s.pos:s.pos+4]) == "true" {
			s.pos += 4
			return true
		}
		return false
	case 'f':
		if s.pos+5 <= len(s.data) && string(s.data[s.pos:s.pos+5]) == "false" {
			s.pos += 5
			return true
		}
		return false
	case 'n':
		if s.pos+4 <= len(s.data) && string(s.data[s.pos:s.pos+4]) == "null" {
			s.pos += 4
			return true
		}
		return false
	default:
		// JSON number
		start := s.pos
		for s.pos < len(s.data) {
			c := s.data[s.pos]
			if (c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E' {
				s.pos++
			} else {
				break
			}
		}
		return s.pos > start
	}
}

func unquoteKey(raw []byte) []byte {
	if len(raw) < 2 {
		return raw
	}
	inner := raw[1 : len(raw)-1]
	if bytes.IndexByte(inner, '\\') < 0 {
		return inner
	}
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		return inner
	}
	return []byte(s)
}

func writeTagLen(h io.Writer, tag string, n uint64) {
	var lenBuf [8]byte
	_, _ = io.WriteString(h, tag)
	_, _ = h.Write([]byte{':'})
	binary.BigEndian.PutUint64(lenBuf[:], n)
	_, _ = h.Write(lenBuf[:])
}

func writeTaggedString(h io.Writer, tag, s string) {
	writeTagLen(h, tag, uint64(len(s)))
	_, _ = io.WriteString(h, s)
	_, _ = h.Write([]byte{0})
}

func writeTaggedBytes(h io.Writer, tag string, b []byte) {
	writeTagLen(h, tag, uint64(len(b)))
	_, _ = h.Write(b)
	_, _ = h.Write([]byte{0})
}

func writeTaggedCanonicalJSON(h io.Writer, tag string, raw []byte) int {
	canon := canonicalizeJSON(raw)
	writeTaggedBytes(h, tag, canon)
	return len(canon)
}

func canonicalizeJSON(raw []byte) []byte {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return trimmed
	}
	var buf bytes.Buffer
	buf.Grow(len(trimmed))
	encodeCanonical(&buf, v)
	return buf.Bytes()
}

func encodeCanonical(buf *bytes.Buffer, v any) {
	switch val := v.(type) {
	case nil:
		buf.WriteString("null")
	case bool:
		if val {
			buf.WriteString("true")
		} else {
			buf.WriteString("false")
		}
	case json.Number:
		buf.WriteString(val.String())
	case string:
		b, _ := json.Marshal(val)
		buf.Write(b)
	case []any:
		buf.WriteByte('[')
		for i, elem := range val {
			if i > 0 {
				buf.WriteByte(',')
			}
			encodeCanonical(buf, elem)
		}
		buf.WriteByte(']')
	case map[string]any:
		keys := make([]string, 0, len(val))
		for k := range val {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		buf.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				buf.WriteByte(',')
			}
			kb, _ := json.Marshal(k)
			buf.Write(kb)
			buf.WriteByte(':')
			encodeCanonical(buf, val[k])
		}
		buf.WriteByte('}')
	default:
		b, _ := json.Marshal(val)
		buf.Write(b)
	}
}
