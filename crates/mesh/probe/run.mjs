import { readFile } from "node:fs/promises";

const wasmPath = process.argv[2];
if (!wasmPath) {
  console.error("usage: node run.mjs <module.wasm>");
  process.exit(2);
}

const { instance } = await WebAssembly.instantiate(await readFile(wasmPath), {});
const { canonical_len, receipt_digest, memory } = instance.exports;

const len = canonical_len();
const ptr = receipt_digest();
const digest = Buffer.from(new Uint8Array(memory.buffer, ptr, 32)).toString("hex");

console.log(`canonical_len ${len}`);
console.log(`digest ${digest}`);
