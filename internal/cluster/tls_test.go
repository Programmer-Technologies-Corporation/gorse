// Copyright 2026 gorse Project Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package cluster

import (
	"testing"

	"github.com/gorse-io/gorse/common/util"
	"github.com/spf13/pflag"
	"github.com/stretchr/testify/require"
)

func TestTLSFlags(t *testing.T) {
	for mask := 0; mask < 8; mask++ {
		flags := pflag.NewFlagSet("node", pflag.ContinueOnError)
		AddTLSFlags(flags)
		for i, flag := range []string{"ssl-ca", "ssl-cert", "ssl-key"} {
			if mask&(1<<i) != 0 {
				require.NoError(t, flags.Set(flag, flag+".pem"))
			}
		}
		cfg, err := TLSConfig(flags)
		switch mask {
		case 0:
			require.NoError(t, err)
			require.Nil(t, cfg)
		case 7:
			require.NoError(t, err)
			require.Equal(t, &util.TLSConfig{SSLCA: "ssl-ca.pem", SSLCert: "ssl-cert.pem", SSLKey: "ssl-key.pem"}, cfg)
		default:
			require.Error(t, err)
			require.Nil(t, cfg)
		}
	}
}
