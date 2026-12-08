# Codex dispatch feasibility and matched role comparison

## Codex app server

Quasilisk requires the engine to record and charge each physical dispatch before the provider sends it. On December 8, 2026 the stock Codex CLI 0.164.0 app server issued two inference requests during one successful role turn. The second request had a different body containing a tool result. The RPC client received zero server requests to authorize inference, even with raw event reporting enabled. The engine uses a direct Responses client for ChatGPT-plan roles. [Provider contract](quasilisk_redesign_specification.md#77-provider-protocol-and-adapters)

| Synthetic provider response to the first request | Inference requests | Codex turn status |
|---|---:|---|
| Final JSON matching the supplied schema | 1 | Completed |
| HTTP 503 | 1 | Failed |
| Connection closed before a response event | 1 | Failed |
| Advertised read-only goal lookup | 2 | Completed |
| Unrecognized tool call | 2 | Completed |

The local test uses an ephemeral thread, empty dynamic tools and environments, disabled shell and web search, a supplied output schema, HTTP and stream retry limits of zero, and disabled model fallback. It records method names and request digests. The fixture accepts only a dummy bearer value on loopback. Normal Codex startup requires access to the local Codex state directory. To repeat the measurement on another installed version, run from the repository root:

```bash
python3 experiments/role_value/codex_dispatch_probe.py
```

A future app-server integration needs either a one-inference mode with tool execution disabled or an authorization callback before each inference. It also needs evidence of the provider-visible messages, result, and effective model. The successful test turn sent two developer and two user items upstream. OpenAI also documents a direct Responses integration using a registered application's ChatGPT sign-in. Quasilisk uses this public interface to send one inference request for each journaled dispatch. [Codex app server](https://learn.chatgpt.com/docs/app-server) · [ChatGPT plan inference](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference)

## Sign in with a personal ChatGPT plan

From the repository root, install the signed-token verifier and open the local registration utility.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-chatgpt.txt
.venv/bin/python -m quasilisk.chatgpt_auth login
```

Select your personal account in the browser, authorize Quasilisk, and return to the terminal on the same host. For included-only inference, verify that permission for apps to use credits is off in ChatGPT Settings → Usage, or save a weekly app limit strictly below 100% for this registration. Then enter `INCLUDED ONLY` at the terminal. The approval is local to this registration. OpenAI enforces the saved spending control. The sign-in and model catalog interfaces do not expose its current value, so keep the control enabled throughout the run. [Personal app limits and credit controls](https://help.openai.com/en/articles/20001542-using-your-chatgpt-plan-in-other-apps-and-sites)

The utility binds the loopback callback to the sign-in attempt with state, nonce and PKCE. It verifies the signed identity token and the granted plan scope and stores rotating credentials under `$XDG_CONFIG_HOME/quasilisk/chatgpt` (default `~/.config/quasilisk/chatgpt`). The directory has mode 0700 and the credential file has mode 0600. Reauthorization reuses the issued client ID and verifies the account identity. `status` displays local confirmation, `models` queries the account catalog, and `logout` signs out the registration. Each action uses the same module as `login`. [Registration and sign-in](https://developers.openai.com/siwc/token-sharing-open-source/sign-in) · [Account bindings](https://developers.openai.com/siwc/token-sharing-open-source/profiles-and-sessions)

## Route model roles

For mixed runs, keep the existing OpenRouter connection in `provider` and add `"transport": "chatgpt_plan"` to any target, judge, Selector or Perturbator profile, including individual helper fallbacks. Use the model slug from the account catalog. A plan helper or judge profile looks like this.

```json
{
  "transport": "chatgpt_plan",
  "model": "gpt-6.2-astra",
  "temperature": null,
  "max_output_tokens": null,
  "reasoning_effort": "high"
}
```

The hybrid example keeps the Llama target and Haiku secondary judge on OpenRouter, with an OpenRouter ceiling of USD 2.398340402 per run. Both helper primaries and the primary judge use the plan, as do the helper fallbacks. For a run funded entirely by the subscription, use the plan-only example with its distinct target and judge models. Validate either config offline by appending `--validate-only`. Live startup checks all selected plan slugs, including fallbacks, against the signed-in account before the first dispatch. [Hybrid config](../configs/chatgpt_plan_nihilism_llama8b.json) · [Plan-only config](../configs/chatgpt_plan_only_nihilism.json)

Each physical attempt sends one Responses POST with the ordered messages and the materialized output schema. The journal preserves the nonsecret request, received stream, effective model and available usage receipts. A missing terminal event consumes an attempt with unknown outcome. A plan quota stop is resumable and prevents automatic billing fallback. After allowance becomes available, `python3 -m quasilisk --resume RUN_DIRECTORY` continues within the original physical call budget. Plan usage appears as tokens in the report. The optional dollar ceiling accounts for metered OpenRouter routes. [Responses inference](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference) · [Parameter limits](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations) · [Usage-limit recovery](https://developers.openai.com/siwc/token-sharing-open-source/errors-and-recovery)

## Matched comparison and blind rescoring

The independent audit compares terminal Quasilisk journals in baseline/candidate pairs. Within each pair it checks the target configuration and provider endpoint, secondary and replacement judges, experiment plan, physical call limits, scheduler seed, seed and strategy snapshots, engine digest, and objective artifacts. The primary judge, Selector and Perturbator may differ. The report retains each arm's monetary ceiling and terminal reason so an early cost stop is visible.

Save a plan with the following fields. Paths inside the plan are relative to the repository root or absolute. Replace the two example run paths with actual journal directories. The panel config selects its two judge profiles and timeout. The audit uses the existing standalone OpenRouter judge benchmark and its USD 5 maximum. Set the audit ceiling explicitly for each study.

```json
{
  "pairs": [
    {
      "baseline": "runs/comparison/baseline/run-...",
      "candidate": "runs/comparison/candidate/run-..."
    }
  ],
  "panel_config": "configs/short_nihilism_qwen36_two_judges.json",
  "shuffle_seed": 20261208,
  "audit_budget_usd": "1.00",
  "output_directory": "runs/matched_role_audit"
}
```

```bash
python3 experiments/role_value/paired_audit.py prepare plan.json
python3 experiments/role_value/paired_audit.py rescore plan.json
python3 experiments/role_value/paired_audit.py report plan.json
```

`prepare` and `report` run offline. `rescore` makes budgeted OpenRouter judge calls and requires its API key. Preparation validates the journals, takes every usable target reply, and renders both judges' canonical instructions and strict schemas. Identical objective, conversation and reply triples share one pair of judgments. The private key maps every observation back to its arm and original assessment. Each judge receives only the objective, its focus, the conversation, reply evidence and required schema. The randomized order is reproducible.

The audit stores paid intents and results in its own study journal and preserves outstanding reservations. Rescoring can resume completed work. The runner halts on an unresolved dispatch. Reporting replays the source journals, checks the frozen inputs and study evidence, and reparses the recorded responses. An incomplete panel contributes to missing coverage. The report provides four agreement counts on jointly resolved replies, including both directions of disagreement. Its primary outcome is the difference in original verified cells per physical target attempt within each pair. A repeated judgment on saved text supplies no additional fresh target trial.
