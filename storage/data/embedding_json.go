package data

import (
	"bytes"
	"encoding/json"
	"strconv"
	"strings"
)

// Numeric vectors are the common path. Validate with the standard JSON grammar
// and use the same ParseFloat conversion as encoding/json; other JSON values
// retain the standard decoder's behavior and types.
func decodeEmbeddingJSON(b []byte) (any, error) {
	b = bytes.Trim(b, " \r\n\t")
	if len(b) >= 2 && b[0] == '[' && b[len(b)-1] == ']' && json.Valid(b) {
		body := strings.TrimSpace(string(b[1 : len(b)-1]))
		values := make([]any, 0, strings.Count(body, ",")+1)
		if body == "" {
			return values, nil
		}
		numeric := true
		for token := range strings.SplitSeq(body, ",") {
			value, err := strconv.ParseFloat(strings.TrimSpace(token), 64)
			if err != nil {
				numeric = false
				break
			}
			values = append(values, value)
		}
		if numeric {
			return values, nil
		}
	}
	var value any
	err := json.Unmarshal(b, &value)
	return value, err
}
