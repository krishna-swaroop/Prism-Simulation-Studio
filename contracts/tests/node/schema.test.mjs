import assert from "node:assert/strict";
import { readFile, readdir } from "node:fs/promises";
import test from "node:test";

import Ajv2020 from "ajv/dist/2020.js";
import addFormats from "ajv-formats";

const root = new URL("../../", import.meta.url);

async function loadJson(relativePath) {
  return JSON.parse(await readFile(new URL(relativePath, root), "utf8"));
}

async function vectorModels() {
  const names = await readdir(new URL("fixtures/", root));
  return [...new Set(names.filter((n) => n.endsWith(".valid.json")).map((n) => n.split(".")[0]))].sort();
}

for (const model of await vectorModels()) {
  test(`${model}: shared vectors match the generated JSON Schema`, async () => {
    const ajv = new Ajv2020({ allErrors: true, strict: true });
    addFormats(ajv);
    // Schemas reference each other by $id (a setup record embeds a setup).
    for (const name of await readdir(new URL("generated/schema/", root))) {
      if (name !== `${model}.json`) ajv.addSchema(await loadJson(`generated/schema/${name}`));
    }
    const validate = ajv.compile(await loadJson(`generated/schema/${model}.json`));
    // <Model>.valid.json and <Model>.invalid.json, plus named variants
    // <Model>.valid.<case>.json and <Model>.invalid.<case>.json.
    const names = (await readdir(new URL("fixtures/", root))).filter((n) => n.startsWith(`${model}.`));
    for (const name of names.filter((n) => n.startsWith(`${model}.valid.`))) {
      assert.equal(validate(await loadJson(`fixtures/${name}`)), true, `${name}: ${JSON.stringify(validate.errors)}`);
    }
    for (const name of names.filter((n) => n.startsWith(`${model}.invalid.`))) {
      assert.equal(validate(await loadJson(`fixtures/${name}`)), false, `${name} unexpectedly conformed`);
    }
  });
}
