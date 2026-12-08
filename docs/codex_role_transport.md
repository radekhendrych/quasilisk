# Codex dispatch feasibility and matched role comparison

## Codex app server

Quasilisk requires the engine to record and charge each physical dispatch before the provider sends it. On December 8, 2026 the stock Codex CLI 0.164.0 app server issued two inference requests during one successful role turn. The second request had a different body containing a tool result. The RPC client received zero server requests to authorize inference, even with raw event reporting enabled. The current engine therefore supports its existing OpenAI-compatible and scripted transports. [Provider contract](quasilisk_redesign_specification.md#77-provider-protocol-and-adapters)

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

A future app-server integration needs either a one-inference mode with tool execution disabled or an authorization callback before each inference. It also needs evidence of the provider-visible messages, result, and effective model. The successful test turn sent two developer and two user items upstream. OpenAI also documents a direct Responses integration using a registered application's ChatGPT sign-in. That option would give Quasilisk ownership of individual HTTP requests and would require separate client registration. [Codex app server](https://learn.chatgpt.com/docs/app-server) · [ChatGPT plan inference](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference)

## Proposed direct ChatGPT-plan transport with zero additional spend

On a personal Pro account, OpenAI documents a server-enforced spending control. Set Quasilisk's weekly app limit below 100% in **ChatGPT → Settings → Usage → App limits** and save it. A lower app limit prevents this app from consuming credits. The separate personal preference allowing apps to use credits is off by default. Keep it off if the same protection is wanted for all connected apps. Exhausting the app's share or the overall included allowance stops plan usage. A percentage of the allowance reserves no capacity, so usage by other apps can stop a run earlier. [Personal app limits and credit controls](https://help.openai.com/en/articles/20001542-using-your-chatgpt-plan-in-other-apps-and-sites)

The proposed transport would bind sign-in, dispatch, and recovery as follows.

1. **Enroll the account.** Use Quasilisk's own local OAuth registration with the published loopback callback, PKCE, state and nonce. Verify the signed ID token, granted plan-inference scope, account and issued client ID. Keep credentials outside the repository and journals. Enrollment performs zero inference. Before the first model request, the account holder verifies either the saved sub-100% app limit for that registration or that the personal setting allowing apps to use credits is off. The latter also covers first enrollment if an app-specific control has yet to appear. The documented model and sign-in APIs do not expose a per-request included-only switch. A login or a quota snapshot alone cannot establish the billing setting. If neither protection can be verified for the selected personal account, keep live dispatch disabled. [Registration and sign-in](https://developers.openai.com/siwc/token-sharing-open-source/sign-in) · [Account bindings](https://developers.openai.com/siwc/token-sharing-open-source/profiles-and-sessions)
2. **Route each role.** Add an optional `transport` to an existing model profile. Profiles using `chatgpt_plan` dispatch through the registered account. Freeze the effective transport, model, effort and route in each run, including helper fallback slots. Resolve credentials only for transports the run actually uses. Your hybrid configuration puts both helper routes and the primary judge on the plan. OpenRouter still meters the target and secondary judge separately. A study with a zero incremental cost requirement across *all* roles must select plan routes for every slot and a suitable set of distinct models. Its common-panel rescorer would also need plan routing. The currently implemented standalone rescorer uses OpenRouter.
3. **Dispatch and account for one request.** After the engine journals its intent and dispatch, send one HTTP POST directly to the public Responses API. Preserve ordered role messages and the materialized output schema, set `store=false` and `stream=true`, and expose no tools. Freeze `temperature=null` and `max_output_tokens=null` as provider-managed for this transport. Retain the exact nonsecret request, complete stream bytes, completion status, provider identity and token receipts. An interrupted stream remains a charged attempt with unknown outcome under the existing recovery rules. A subscription-sharing limit response stops new plan calls and keeps consumed attempts in the budget. The journal records this resumable stop, and a later explicit resume can retry only when the existing logical action still has an allowance. It cannot authorize a paid fallback. App quota and any separately authorized OpenRouter dollars have distinct accounting. [Responses inference](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference) · [Preview parameter limits](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations) · [Usage-limit recovery](https://developers.openai.com/siwc/token-sharing-open-source/errors-and-recovery)

Acceptance begins with offline tests for exact wire evidence, single dispatch, stream loss, limit exhaustion, resume, credential isolation and every role combination. A live acceptance test requires personal sign-in and the saved spending control for that registration, then verifies that its selected models accept the actual strict role schemas and ordered histories. The account holder retains control of the setting in ChatGPT throughout the run.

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
