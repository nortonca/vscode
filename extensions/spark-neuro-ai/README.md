# Spark

Spark is the built-in agentic coding panel for Spark Code. It lives in the
**right-hand (secondary) side bar** and turns coding into a hands-free loop:

1. You ask Spark to build, edit, or explain.
2. After every answer, Spark proposes the **next move** as a "spark".
3. You accept that spark **just by raising your eyebrows** — detected by the
   Neurosity Crown — or by clicking **Run Spark**.

Then it proposes the next spark, and the loop continues.

## How it works

- **Continuous sparks.** After each turn Spark drafts follow-up prompts from the
  active editor and conversation. The strongest one is "armed" in the **Next
  Spark** card; the rest appear as chips you can arm with a click.
- **Hands-free accept.** When Neurosity is connected, the armed spark shows a
  live eyebrow-signal meter. Cross the threshold and Spark runs it for you.
- **BYOK.** Bring your own key for OpenAI, Anthropic, or any OpenAI-compatible
  endpoint. Keys are stored in VS Code SecretStorage.
- **Edits as diffs.** Edit requests open a diff; accept with a click or an
  eyebrow raise. The edit always takes precedence over an armed spark.

## Setup

1. Open the **Spark** panel on the right (visible by default).
2. Open **⚙ Settings → Model** and set your provider, model, and API key.
3. Type a request and press **Send** (Enter). Sparks appear after the reply.

## Hands-free (Neurosity Crown)

1. Train a Kinesis command in the Neurosity Console (e.g. `eyebrowRaise`).
2. In **⚙ Settings → Neurosity**, save your email/password or ID token, then set
   the device id, Kinesis label, and accept threshold.
3. Click the **brain** icon in the header (or run `Spark: Start Mind Approval`).
4. Raise your eyebrows to accept the armed spark or a pending edit when the
   reported probability is at or above `spark.neurosity.probabilityThreshold`.

## Tools & palettes

- **Spark Browser** (⚙ Settings → Tools) previews local web apps inside the IDE.
- Switch accent palettes in **⚙ Settings → Palette**: Cyberpunk (default),
  Neurogreen, Plasma, Clinical.
