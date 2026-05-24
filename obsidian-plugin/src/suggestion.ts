/**
 * CodeMirror 6 extension that paints inline "ghost text" at the cursor
 * whenever the plugin stores a pending suggestion. Entirely a view concern —
 * the actual suggestion string is owned by the QuillPilotPlugin instance.
 */

import { EditorState, StateEffect, StateField } from "@codemirror/state";
import {
  Decoration,
  DecorationSet,
  EditorView,
  WidgetType,
} from "@codemirror/view";

export interface GhostSuggestion {
  /** Position in the document where the suggestion should appear. */
  from: number;
  /** The text to display (not yet inserted into the document). */
  text: string;
}

/** Effect dispatched to set or clear the current suggestion. */
export const setGhostEffect = StateEffect.define<GhostSuggestion | null>();

class GhostWidget extends WidgetType {
  constructor(readonly text: string) {
    super();
  }

  eq(other: GhostWidget): boolean {
    return other.text === this.text;
  }

  toDOM(): HTMLElement {
    const span = document.createElement("span");
    span.className = "quill-pilot-ghost";
    span.textContent = this.text;
    return span;
  }

  ignoreEvent(): boolean {
    return true;
  }
}

/** A CM6 state field that holds at most one ghost decoration at a time. */
export const ghostField = StateField.define<DecorationSet>({
  create: () => Decoration.none,
  update(deco, tr) {
    // Any document change clears stale ghosts (cursor moved or text typed).
    if (tr.docChanged) deco = Decoration.none;

    for (const e of tr.effects) {
      if (e.is(setGhostEffect)) {
        const s = e.value;
        if (s === null || s.text.length === 0) {
          deco = Decoration.none;
        } else {
          const widget = Decoration.widget({
            widget: new GhostWidget(s.text),
            side: 1, // render AFTER the cursor position
          });
          deco = Decoration.set([widget.range(s.from)]);
        }
      }
    }
    return deco;
  },
  provide: (f) => EditorView.decorations.from(f),
});

/** Is there currently a ghost suggestion visible in this editor state? */
export function ghostIsActive(state: EditorState): boolean {
  const set = state.field(ghostField, false);
  if (!set) return false;
  let any = false;
  set.between(0, state.doc.length, () => {
    any = true;
    return false;
  });
  return any;
}

/** Read the current ghost suggestion text (if any). */
export function currentGhost(state: EditorState): GhostSuggestion | null {
  const set = state.field(ghostField, false);
  if (!set) return null;
  let found: GhostSuggestion | null = null;
  set.between(0, state.doc.length, (from, _to, deco) => {
    const w = (deco.spec as any).widget as GhostWidget | undefined;
    if (w) found = { from, text: w.text };
    return false;
  });
  return found;
}
