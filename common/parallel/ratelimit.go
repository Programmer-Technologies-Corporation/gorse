package parallel

import (
	"time"

	"github.com/juju/ratelimit"
)

var (
	ChatCompletionBackoff                     = time.Duration(0)
	ChatCompletionRequestsLimiter RateLimiter = &Unlimited{}
	ChatCompletionTokensLimiter   RateLimiter = &Unlimited{}
	EmbeddingBackoff                          = time.Duration(0)
	EmbeddingRequestsLimiter      RateLimiter = &Unlimited{}
	EmbeddingTokensLimiter        RateLimiter = &Unlimited{}
)

func perMinute(limit int) RateLimiter {
	if limit <= 0 {
		return &Unlimited{}
	}
	// Keep whole-second bursts for large quotas. Below 60 per minute
	// the interval must increase instead of rounding the bucket to zero.
	if limit < 60 {
		return ratelimit.NewBucket(time.Minute/time.Duration(limit), 1)
	}
	quantum := int64(limit / 60)
	return ratelimit.NewBucketWithQuantum(time.Second, quantum, quantum)
}

func InitChatCompletionLimiters(rpm, tpm int) {
	ChatCompletionBackoff = 0
	if rpm > 0 {
		ChatCompletionBackoff = time.Minute / time.Duration(rpm)
	}
	ChatCompletionRequestsLimiter = perMinute(rpm)
	ChatCompletionTokensLimiter = perMinute(tpm)
}

func InitEmbeddingLimiters(rpm, tpm int) {
	EmbeddingBackoff = 0
	if rpm > 0 {
		EmbeddingBackoff = time.Minute / time.Duration(rpm)
	}
	EmbeddingRequestsLimiter = perMinute(rpm)
	EmbeddingTokensLimiter = perMinute(tpm)
}

type RateLimiter interface {
	Take(count int64) time.Duration
}

type Unlimited struct{}

func (n *Unlimited) Take(count int64) time.Duration {
	return 0
}
