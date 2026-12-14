# Serving the agent

During training, the GPU server had no access to model APIs. The agent ran on a workstation, connected through OPAL's
own `mailbox` backend and the official `opal broker` command (both part of `opal-optimizer` 0.3.10).

1. **Training run (GPU server).** It is started with `--backend mailbox:<folder>`. At each decision point it writes
   the request into the mailbox folder and waits.
2. **Broker (workstation).** It reads the request over ssh, runs the agent CLI in a local workspace, and writes the
   reply and the new programs back.

Steps 1 and 2 repeat for about 46 decisions per run. Training is blocked during each decision, so the wall-clock
time of a decision does not change the number of updates.

| Script | Agent | Runs of the report |
|---|---|---|
| `opal_broker_claude.sh` | Claude Code, `claude-opus-5-5`, effort `high` | every agent run except those on Goal |
| `opal_broker_codex.sh` | Codex, `gpt-6-astra`, effort `xhigh` | the Goal runs |

```bash
HOST=my-gpu-server MAILBOX=/path/to/data/mailbox VENV=/path/to/venv ./opal_broker_claude.sh
```

Requirements and settings:
- The agent CLIs use your own subscription login; no API key is needed.
- One broker serves one mailbox. For parallel agent runs, give each run its own mailbox (`MAILBOX=...` in
  `scripts/e1_spatial.sh`) and start one broker per mailbox.
- The settings that matter for comparison are the model and the reasoning effort. Each run's dataset folder records
  the messages the agent received and its replies (`opal/decisions/`).
