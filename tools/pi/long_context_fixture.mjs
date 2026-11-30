// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
// Deterministic synthetic record data; no model or SDK dependency.
export function fixture(spec) {
  let seed=spec.seed,dense='';
  for(let i=0;i<spec.filler_chars;i++) {seed=(Math.imul(seed,1664525)+1013904223)>>>0;dense+='0123456789ABCDEF'[seed>>>28];}
  const rows=dense.match(/.{1,100}/g);
  rows.splice(Math.floor(rows.length/3),0,'RECORD_A='+spec.a);
  rows.splice(Math.floor(2*rows.length/3),0,'RECORD_B='+spec.b);
  return rows.join('\n')+'\n';
}
