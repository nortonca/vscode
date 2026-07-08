# BioLLM COR assets

BioLLM COR runs **dependency-free** inside the IDE: it loads a compact generative
model (`cl1_generative_model_v1`) and replays it in the built-in TypeScript simulator.
No Python, boto3, numpy, or h5py — nothing for the end user to install.

## Files

- `default_model.json` — the model bundled with the IDE. BioLLM COR uses this when no
  COS keys are baked/stored or when the live fetch fails, so COR always works out of the
  box from download.
- `keyring.json` — AES-256-GCM–encrypted IBM COS HMAC credentials (obfuscated). Shipped
  as an **empty placeholder**; the runtime treats it as "no keys" and uses the bundled
  model until real keys are baked in.

## Baking real keys (vendor, before packaging)

```
cd extensions/spark-neuro-ai
COR_COS_ACCESS_KEY_ID=<hmac-access-key-id> \
COR_COS_SECRET_ACCESS_KEY=<hmac-secret-access-key> \
node scripts/embed-cor-keys.mjs
```

This overwrites `keyring.json` with the obfuscated credentials. With keys present, COR
fetches the latest fitted model from COS (`spark.cos.modelKey`, default
`models/cl1_generative_model_v1.json`) and falls back to `default_model.json` if the
object is missing or the network is unavailable.

**Security:** the keyring is OBFUSCATION, not real secrecy — a determined user can read
the app's code and recover the key. Bake a COS credential scoped to **read-only**
`GetObject`/`ListBucket` on the recordings bucket only. For true secrecy, front COS with
a backend proxy instead of shipping a key.

## Producing/refreshing the fitted model in COS

Use the Python framework (on a machine that has the deps) to fit a model from the assured
corpus and upload it:

```
python -m cl1_data_framework.corpus_model --manifest assured_corpus.json --out cl1_generative_model_v1.json
# then upload cl1_generative_model_v1.json to  s3://<bucket>/models/  (or your spark.cos.modelKey)
```

To refresh the bundled offline default, copy that JSON over `default_model.json`.
