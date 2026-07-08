#!/usr/bin/env node
// Bake IBM COS HMAC credentials into assets/cor/keyring.json for BioLLM COR.
//
// Usage (before packaging the IDE):
//   COR_COS_ACCESS_KEY_ID=... COR_COS_SECRET_ACCESS_KEY=... node scripts/embed-cor-keys.mjs
//   node scripts/embed-cor-keys.mjs --placeholder    # write an empty (no-op) keyring
//
// The credentials are AES-256-GCM encrypted under a shared passphrase (see
// src/corKeyring.ts). This is OBFUSCATION, not real secrecy — use a COS credential
// scoped to read-only GetObject/ListBucket on the recordings bucket only.
import crypto from "node:crypto";
import { writeFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

// Must match KEYRING_PASSPHRASE in src/corKeyring.ts.
const KEYRING_PASSPHRASE = "spark-cor::biollm-cortical-labs::v1";

const placeholder = process.argv.includes("--placeholder");
const accessKeyId = placeholder ? "" : (process.env.COR_COS_ACCESS_KEY_ID || process.argv[2] || "");
const secretAccessKey = placeholder ? "" : (process.env.COR_COS_SECRET_ACCESS_KEY || process.argv[3] || "");

if (!placeholder && (!accessKeyId || !secretAccessKey)) {
  console.error("Provide COR_COS_ACCESS_KEY_ID and COR_COS_SECRET_ACCESS_KEY (env or args), or pass --placeholder.");
  process.exit(1);
}

const salt = crypto.randomBytes(16);
const iv = crypto.randomBytes(12);
const key = crypto.scryptSync(KEYRING_PASSPHRASE, salt, 32);
const cipher = crypto.createCipheriv("aes-256-gcm", key, iv);
const plaintext = JSON.stringify({ accessKeyId, secretAccessKey });
const data = Buffer.concat([cipher.update(plaintext, "utf8"), cipher.final()]);
const tag = cipher.getAuthTag();

const out = {
  v: 1,
  alg: "aes-256-gcm",
  salt: salt.toString("base64"),
  iv: iv.toString("base64"),
  tag: tag.toString("base64"),
  data: data.toString("base64")
};

const here = dirname(fileURLToPath(import.meta.url));
const dir = join(here, "..", "assets", "cor");
mkdirSync(dir, { recursive: true });
const file = join(dir, "keyring.json");
writeFileSync(file, JSON.stringify(out, null, 2) + "\n");
console.log(placeholder
  ? `Wrote placeholder (empty) keyring -> ${file}. BioLLM COR will use the bundled model until real keys are baked.`
  : `Baked obfuscated COS credentials -> ${file}. Keep the raw keys out of version control.`);
