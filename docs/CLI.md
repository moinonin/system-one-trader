# System 1 CLI Reference

The CLI command is `s1`. Commands are added in the sprint that implements them;
groups listed in `s1 --help` but not yet mounted are planned, not stubs.

## Global options

```
s1 [--version] [--config PROFILE] [--log-level LEVEL] [--json] COMMAND
```

| Option | Meaning |
| --- | --- |
| `--version` | Print `system1 <version>` and exit. |
| `--config` | Select a YAML profile by name (`development`, `production`). |
| `--log-level` | Logging level (default `INFO`). |
| `--json` | Emit machine-readable JSON logs. |

## `s1 config`

```
s1 config show
s1 config validate
```

`config show` prints the resolved configuration as JSON with `api_key` and
`api_secret` replaced by `REDACTED`.

`config validate` exits `0` and prints `{"status":"valid",...}` when the
resolved configuration is valid. It exits `2` and prints
`{"error":{"code":"INVALID_CONFIG","message":"..."}}` otherwise.

### Configuration precedence

```
environment variables  >  profile YAML  >  default.yaml  >  code defaults
```

Environment variables use the `SYSTEM1_` prefix and `__` for nesting:

```bash
SYSTEM1_TRADING__MODE=paper
SYSTEM1_TRADING__LIVE_AUTHORIZED=false
SYSTEM1_EXCHANGE__API_KEY=...
SYSTEM1_EXCHANGE__API_SECRET=...
SYSTEM1_DATABASE__URL=sqlite:///data/system1.db
```

`trading.mode=live` is rejected unless `trading.live_authorized=true`.
