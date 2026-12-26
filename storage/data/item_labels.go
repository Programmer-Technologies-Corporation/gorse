package data

import (
	"context"
	"errors"
)

var ErrNonObjectItemLabels = errors.New("item labels are not a JSON object and cannot be merged")

// mergeItemLabels applies a top-level key merge: keys in patch replace keys in the
// existing label object and null values delete keys. Items whose labels are not
// an object (legacy string arrays) cannot be merged.
func mergeItemLabels(existing any, patch map[string]any) (map[string]any, error) {
	merged := make(map[string]any)
	switch labels := existing.(type) {
	case nil:
	case map[string]any:
		for key, value := range labels {
			merged[key] = value
		}
	default:
		return nil, ErrNonObjectItemLabels
	}
	for key, value := range patch {
		if value == nil {
			delete(merged, key)
		} else {
			merged[key] = value
		}
	}
	return merged, nil
}

// AtomicItemLabelPatcher is optional. The validator runs against the actual
// merged object while the item row is locked, retaining endpoint size/vector
// checks without a read/modify/write race with a viewer-count projection.
type AtomicItemLabelPatcher interface {
	PatchItemLabelsAtomic(context.Context, string, map[string]any, func(Item) error) (Item, bool, error)
}

// PatchItemLabels uses the locked row where supported. Callers must serialize
// writes for stores that need the read-modify-write fallback.
func PatchItemLabels(ctx context.Context, db Database, itemID string, patch map[string]any, validate func(Item) error) (Item, error) {
	if patcher, ok := db.(AtomicItemLabelPatcher); ok {
		item, handled, err := patcher.PatchItemLabelsAtomic(ctx, itemID, patch, validate)
		if handled || err != nil {
			return item, err
		}
	}
	item, err := db.GetItem(ctx, itemID)
	if err != nil {
		return Item{}, err
	}
	item.Labels, err = mergeItemLabels(item.Labels, patch)
	if err != nil {
		return Item{}, err
	}
	if err := validate(item); err != nil {
		return Item{}, err
	}
	return item, db.ModifyItem(ctx, itemID, ItemPatch{Labels: item.Labels})
}
