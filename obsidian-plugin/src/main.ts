import {
  Editor,
  MarkdownView,
  Notice,
  Plugin,
  debounce,
} from "obsidian";
import { Prec } from "@codemirror/state";
import { EditorView, keymap } from "@codemirror/view";

import { QuillPilotClient } from "./api";
import {
  DEFAULT_SETTINGS,
  QuillPilotSettings,
  QuillPilotSettingsTab,
} from "./settings";
import {
  currentGhost,
  ghostField,
  ghostIsActive,
  setGhostEffect,
} from "./suggestion";

export default class QuillPilotPlugin extends Plugin {
  settings!: QuillPilotSettings;
  client!: QuillPilotClient;

  /** Status bar element showing idle / loading / error state. */
  private statusEl: HTMLElement | null = null;

  /** AbortController for the currently-in-flight /suggest call (if any). */
  private inflight: AbortController | null = null;

  /** Debounced request trigger. Rebuilt whenever the delay setting changes. */
  private triggerSuggestion: ReturnType<typeof debounce> | null = null;

  async onload() {
    await this.loadSettings();
    this.client = new QuillPilotClient(this.settings.serverUrl);

    this.statusEl = this.addStatusBarItem();
    this.setStatus("idle");

    this.addSettingTab(new QuillPilotSettingsTab(this.app, this));

    // Core editor extension: the ghost decoration field + a Tab/Esc keymap.
    this.registerEditorExtension([
      ghostField,
      // High-precedence keymap so Tab/Esc reach us before default handlers.
      Prec.highest(
        keymap.of([
          {
            key: "Tab",
            run: (view) => this.acceptGhost(view),
          },
          {
            key: "Escape",
            run: (view) => this.dismissGhost(view),
          },
        ]),
      ),
      // Listen to every editor update; if the user typed, schedule a new request.
      EditorView.updateListener.of((update) => {
        if (!this.settings.enabled) return;
        if (!update.docChanged) return;

        // Any document change invalidated the old ghost (handled in ghostField).
        this.abortInflight();
        this.setStatus("idle");
        this.scheduleSuggest(update.view);
      }),
    ]);

    this.rebuildTrigger();

    this.addCommand({
      id: "quill-pilot-force-suggest",
      name: "Force a suggestion now",
      hotkeys: [{ modifiers: ["Mod", "Shift"], key: " " }],
      editorCallback: (editor, view) => {
        const cm = (editor as unknown as { cm?: EditorView }).cm;
        if (cm) this.requestSuggest(cm, true);
      },
    });

    this.addCommand({
      id: "quill-pilot-toggle",
      name: "Toggle suggestions on/off",
      callback: async () => {
        this.settings.enabled = !this.settings.enabled;
        await this.saveSettings();
        new Notice(`Quill Pilot ${this.settings.enabled ? "enabled" : "disabled"}`);
      },
    });

    this.addCommand({
      id: "quill-pilot-check-server",
      name: "Check server connection",
      callback: async () => {
        try {
          const h = await this.client.health();
          new Notice(
            `Quill Pilot OK — ${(h.params / 1e6).toFixed(1)}M params, ${h.trained_steps.toLocaleString()} steps, ${h.device}`,
          );
        } catch (e: unknown) {
          new Notice(`Quill Pilot server unreachable: ${(e as Error).message}`);
        }
      },
    });
  }

  onunload() {
    this.abortInflight();
  }

  // --------------------------------------------------------------------- //
  // Settings
  // --------------------------------------------------------------------- //

  async loadSettings() {
    this.settings = Object.assign({}, DEFAULT_SETTINGS, await this.loadData());
  }

  async saveSettings() {
    await this.saveData(this.settings);
    this.client.setBaseUrl(this.settings.serverUrl);
    this.rebuildTrigger();
  }

  private rebuildTrigger() {
    this.triggerSuggestion = debounce(
      (view: EditorView) => this.requestSuggest(view, false),
      this.settings.triggerDelayMs,
      true,
    );
  }

  // --------------------------------------------------------------------- //
  // Request lifecycle
  // --------------------------------------------------------------------- //

  private scheduleSuggest(view: EditorView) {
    this.triggerSuggestion?.(view);
  }

  private async requestSuggest(view: EditorView, force: boolean) {
    if (!this.settings.enabled && !force) return;

    const state = view.state;
    const cursor = state.selection.main.head;

    // Only suggest when cursor is at end of line (common autocomplete heuristic).
    const lineEnd = state.doc.lineAt(cursor).to;
    if (cursor !== lineEnd && !force) return;

    const start = Math.max(0, cursor - this.settings.contextChars);
    const prefix = state.doc.sliceString(start, cursor);
    if (prefix.trim().length < 3 && !force) return;

    this.abortInflight();
    this.inflight = new AbortController();
    this.setStatus("loading");

    try {
      const res = await this.client.suggest(
        {
          prefix,
          max_new_tokens: this.settings.maxNewTokens,
          temperature: this.settings.temperature,
          top_k: this.settings.topK,
          stop_at_eot: true,
        },
        this.inflight.signal,
      );

      // Discard if the cursor moved while we were waiting.
      if (view.state.selection.main.head !== cursor) {
        this.setStatus("idle");
        return;
      }

      if (res.suggestion.length === 0) {
        this.setStatus("idle");
        return;
      }

      view.dispatch({
        effects: setGhostEffect.of({ from: cursor, text: res.suggestion }),
      });
      this.setStatus(`${res.tokens_generated} tok · ${res.ms.toFixed(0)}ms`);
    } catch (e: unknown) {
      if ((e as Error).name === "AbortError") return;
      console.error("[quill-pilot]", e);
      this.setStatus(`error`, true);
    } finally {
      this.inflight = null;
    }
  }

  private abortInflight() {
    if (this.inflight) {
      this.inflight.abort();
      this.inflight = null;
    }
  }

  // --------------------------------------------------------------------- //
  // Accept / dismiss
  // --------------------------------------------------------------------- //

  private acceptGhost(view: EditorView): boolean {
    if (!ghostIsActive(view.state)) return false;
    const ghost = currentGhost(view.state);
    if (!ghost) return false;

    view.dispatch({
      changes: { from: ghost.from, to: ghost.from, insert: ghost.text },
      selection: { anchor: ghost.from + ghost.text.length },
      effects: setGhostEffect.of(null),
    });
    this.setStatus("idle");
    return true;
  }

  private dismissGhost(view: EditorView): boolean {
    if (!ghostIsActive(view.state)) return false;
    view.dispatch({ effects: setGhostEffect.of(null) });
    this.setStatus("idle");
    return true;
  }

  // --------------------------------------------------------------------- //
  // Status bar
  // --------------------------------------------------------------------- //

  private setStatus(text: string, isError = false) {
    if (!this.statusEl) return;
    this.statusEl.setText(`✒ ${text}`);
    this.statusEl.classList.toggle("quill-pilot-status", true);
    this.statusEl.classList.toggle("is-loading", text === "loading");
    this.statusEl.classList.toggle("is-error", isError);
  }
}
