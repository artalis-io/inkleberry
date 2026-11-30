// SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
// Explicit Pi client policy, never an inference/HTTP history transformation.
// Call only after abort() has settled and the AgentSession has been disposed.
export function abandonCancelledTurn(manager) {
  const branch=manager.getBranch();
  const marker=branch.at(-1);
  if(marker?.type==='custom' && marker.customType==='ifn-abandoned-cancelled-turn')
    return marker.data; // Already committed; reopening/retrying is harmless.
  const messages=branch.filter(e=>e.type==='message');
  const assistant=messages.at(-1),user=messages.at(-2);
  if(assistant?.message.role!=='assistant' || assistant.message.stopReason!=='aborted' ||
      user?.message.role!=='user')
    throw new Error('Only an aborted turn without tool execution can be abandoned');
  const tail=branch.slice(branch.indexOf(user));
  if(tail.length!==2 || tail[1]!==assistant ||
      (assistant.message.content||[]).some(p=>p.type==='toolCall'))
    throw new Error('Cancelled turn has tool calls or additional state; reconcile it explicitly');
  const originalLeaf=manager.getLeafId();
  const data={format_version:1,user_entry:user.id,assistant_entry:assistant.id,
    original_leaf:originalLeaf,resume_from:user.parentId};
  try {
    if(user.parentId===null) manager.resetLeaf();else manager.branch(user.parentId);
    // This persists the new branch, but does not enter the model's context.
    // Original messages/entries remain byte-identical in the append-only session.
    manager.appendCustomEntry('ifn-abandoned-cancelled-turn',data);
  } catch(error) {
    manager.branch(originalLeaf);
    throw error;
  }
  return data;
}
