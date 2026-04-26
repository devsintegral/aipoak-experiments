#!/usr/bin/env ts-node
import fs from 'fs';
import path from 'path';
import { embedTexts } from '../src/services/embedding.service';

type Row = { id: string; text: string };

function parseCSV(filePath: string): Row[] {
  if (!fs.existsSync(filePath)) {
    console.error(`CSV not found: ${filePath}`);
    process.exit(2);
  }
  const raw = fs.readFileSync(filePath, 'utf8').trim();
  if (!raw) return [];
  const lines = raw.split(/\r?\n/).filter(Boolean);
  let startIndex = 0;
  const header = lines[0].trim();
  if (/^id[,;]text$/i.test(header) || /^"id"[,;]"text"$/i.test(header)) {
    startIndex = 1;
  }
  const rows: Row[] = [];
  for (let i = startIndex; i < lines.length; i++) {
    const line = lines[i];
    const m = line.match(/^\s*"([^"]*)"\s*,\s*"(.*)"\s*$/);
    if (m) {
      rows.push({ id: m[1], text: m[2] });
    } else {
      const idx = line.indexOf(',');
      if (idx >= 0) {
        const id = line.slice(0, idx).replace(/^"|"$/g, '').trim();
        const text = line.slice(idx + 1).replace(/^"|"$/g, '').trim();
        rows.push({ id, text });
      } else {
        console.warn(`Skipping unparsable CSV line ${i + 1}: ${line}`);
      }
    }
  }
  return rows;
}

function usageAndExit(code = 1) {
  console.log('Usage: ts-node scripts/generate_gemini_embeddings.ts --corpus-meta PATH --queries PATH --out-dir OUTDIR');
  process.exit(code);
}

async function main() {
  const argv = process.argv.slice(2);
  const args: any = {};
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--corpus-meta') args.corpusMeta = argv[++i];
    else if (argv[i] === '--queries') args.queries = argv[++i];
    else if (argv[i] === '--out-dir') args.outDir = argv[++i];
    else if (argv[i] === '--help') usageAndExit(0);
  }

  const scriptsDir = path.dirname(__filename);
  const defaultDataDir = path.resolve(scriptsDir, '..', 'data', 'threshold_sample');
  const corpusMeta = path.resolve(args.corpusMeta || path.join(defaultDataDir, 'corpus_meta.csv'));
  const queriesMeta = path.resolve(args.queries || path.join(defaultDataDir, 'queries.csv'));
  const outDir = path.resolve(args.outDir || defaultDataDir);

  if (!process.env.GEMINI_API_KEY) {
    console.error('GEMINI_API_KEY not set in environment. Put it in backend/.env or export GEMINI_API_KEY. Aborting.');
    process.exit(2);
  }

  console.log(`Reading corpus meta: ${corpusMeta}`);
  const corpusRows = parseCSV(corpusMeta);
  console.log(`Found ${corpusRows.length} corpus rows.`);

  console.log(`Reading queries meta: ${queriesMeta}`);
  const queryRows = parseCSV(queriesMeta);
  console.log(`Found ${queryRows.length} query rows.`);

  fs.mkdirSync(outDir, { recursive: true });

  try {
    console.log('Computing corpus embeddings with Gemini...');
    const corpusEmb = await embedTexts(
      corpusRows.map((r) => r.text),
      undefined,
      (completed, total) => {
        console.log(`  corpus progress ${completed}/${total}`);
      }
    );
    const corpusOut = path.join(outDir, 'corpus_embeddings.json');
    fs.writeFileSync(corpusOut, JSON.stringify(corpusEmb));
    console.log(`Saved corpus embeddings to ${corpusOut}`);

    console.log('Computing query embeddings with Gemini...');
    const queryEmb = await embedTexts(
      queryRows.map((r) => r.text),
      undefined,
      (completed, total) => {
        console.log(`  query progress ${completed}/${total}`);
      }
    );
    const queryOut = path.join(outDir, 'query_embeddings.json');
    fs.writeFileSync(queryOut, JSON.stringify(queryEmb));
    console.log(`Saved query embeddings to ${queryOut}`);

    console.log('Done.');
  } catch (e: any) {
    console.error('Embedding generation failed:', e?.message ?? e);
    process.exit(1);
  }
}

main();
